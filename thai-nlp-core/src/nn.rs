//! A small character-level neural network, pure Rust (std only): character
//! embeddings, a stack of dilated residual 1-D convolutions and a per-character
//! logistic output. It labels every character of a text (for example "a
//! sentence ends after this character"), sees about `2^layers` characters on
//! each side, and trains on CPU threads with Adam and hand-written backprop.
//!
//! Every position reads `slots` ids from one embedding table and sums their
//! vectors: slot 0 is the character ([`char_id`]), further slots carry
//! per-position features chosen by the caller (dictionary evidence, for
//! example), with [`NONE`] for an empty slot.
//!
//! Used by [`SentenceNet`](crate::SentenceNet); the layout is generic so other
//! per-character tasks can reuse it.

use std::fs;
use std::path::Path;
use std::thread;

use crate::error::{Error, Result};

const MAGIC: &[u8; 8] = b"TNLPCNN2";
const HEADER: usize = 24;

/// An empty feature slot.
pub const NONE: u32 = u32::MAX;
const KERNEL: usize = 3;

/// Index of a character in an embedding table of `vocab` character rows:
/// ASCII, the Thai block, then everything else hashed.
#[must_use]
pub fn char_id(c: char, vocab: usize) -> usize {
    let u = c as u32;
    let id = match u {
        0..=0x7f => u as usize,
        0x0E00..=0x0E7F => 128 + (u - 0x0E00) as usize,
        _ => 256 + (u.wrapping_mul(0x9E37_79B1) >> 8) as usize % (vocab.saturating_sub(256).max(1)),
    };
    id.min(vocab - 1)
}

/// Shape of a [`CharCnn`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CnnConfig {
    /// Embedding table size (at least 384).
    pub vocab: usize,
    /// Channels.
    pub dim: usize,
    /// Residual convolution layers, dilations 1, 2, 4, ...
    pub layers: usize,
    /// Embedding ids read per position (1: the character only).
    pub slots: usize,
}

impl Default for CnnConfig {
    fn default() -> Self {
        Self {
            vocab: 1024,
            dim: 64,
            layers: 7,
            slots: 1,
        }
    }
}

/// Training settings for [`CharCnn::train`].
#[derive(Debug, Clone, Copy)]
pub struct TrainConfig {
    pub epochs: usize,
    pub learning_rate: f32,
    /// Characters per optimizer step (summed over threads).
    pub batch_chars: usize,
    /// Loss weight of a positive label.
    pub pos_weight: f32,
    pub threads: usize,
    /// Longest training window (longer texts are cut into windows).
    pub max_len: usize,
    pub seed: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            epochs: 5,
            learning_rate: 2e-3,
            batch_chars: 16_384,
            pos_weight: 1.0,
            threads: thread::available_parallelism().map_or(1, |n| n.get()),
            max_len: 1024,
            seed: 1,
        }
    }
}

/// Character CNN parameters, all in one flat vector:
/// embeddings (vocab × dim), then per layer weights (KERNEL × dim × dim,
/// `[k][in][out]`) and bias (dim), then head weights (dim) and bias (1).
#[derive(Debug, Clone)]
pub struct CharCnn {
    cfg: CnnConfig,
    params: Vec<f32>,
}

/// Offsets into the flat parameter vector.
#[derive(Clone, Copy)]
struct Layout {
    d: usize,
    emb: usize,
    layers: usize,
    head: usize,
    total: usize,
}

impl Layout {
    fn new(cfg: CnnConfig) -> Self {
        let d = cfg.dim;
        let emb = 0;
        let layers = cfg.vocab * d;
        let per = KERNEL * d * d + d;
        let head = layers + cfg.layers * per;
        Self {
            d,
            emb,
            layers,
            head,
            total: head + d + 1,
        }
    }
    fn w(&self, l: usize) -> usize {
        self.layers + l * (KERNEL * self.d * self.d + self.d)
    }
    fn b(&self, l: usize) -> usize {
        self.w(l) + KERNEL * self.d * self.d
    }
}

/// Activations of one forward pass, kept for backprop.
struct Trace {
    /// T × slots embedding ids
    ids: Vec<u32>,
    /// x[0..=layers], each T × d
    xs: Vec<Vec<f32>>,
    /// pre-activation z per layer, T × d
    zs: Vec<Vec<f32>>,
    logits: Vec<f32>,
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let n = a.len().min(b.len());
    let (ca, ra) = a[..n].as_chunks::<8>();
    let (cb, rb) = b[..n].as_chunks::<8>();
    for (x, y) in ca.iter().zip(cb) {
        for k in 0..8 {
            acc[k] += x[k] * y[k];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

fn axpy(y: &mut [f32], a: f32, x: &[f32]) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += a * xi;
    }
}

/// Left operand of [`gemm`]: element (m, p) is `a[off + m * rs + p * cs]`.
#[derive(Clone, Copy)]
struct MatA<'a> {
    a: &'a [f32],
    off: usize,
    rs: usize,
    cs: usize,
}

/// `c[m * ldc + n] += Σ_p A(m, p) · b[p * ldb + n]` for m < `m`, n < `n`, p < `k`.
/// Register-blocked; on x86-64 the same code is also compiled for AVX-512 and
/// for AVX2 + FMA, chosen at run time.
fn gemm(
    c: &mut [f32],
    ldc: usize,
    (m, n, k): (usize, usize, usize),
    a: MatA,
    b: &[f32],
    ldb: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") {
            // SAFETY: the CPU supports the features `gemm_avx512` is compiled for.
            unsafe { gemm_avx512(c, ldc, (m, n, k), a, b, ldb) };
            return;
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: the CPU supports the features `gemm_avx2` is compiled for.
            unsafe { gemm_avx2(c, ldc, (m, n, k), a, b, ldb) };
            return;
        }
    }
    gemm_body::<false, 4, 16>(c, ldc, (m, n, k), a, b, ldb);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
fn gemm_avx512(
    c: &mut [f32],
    ldc: usize,
    mnk: (usize, usize, usize),
    a: MatA,
    b: &[f32],
    ldb: usize,
) {
    gemm_body::<true, 8, 32>(c, ldc, mnk, a, b, ldb);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn gemm_avx2(
    c: &mut [f32],
    ldc: usize,
    mnk: (usize, usize, usize),
    a: MatA,
    b: &[f32],
    ldb: usize,
) {
    gemm_body::<true, 4, 16>(c, ldc, mnk, a, b, ldb);
}

#[inline(always)]
fn madd<const FMA: bool>(x: f32, y: f32, acc: f32) -> f32 {
    if FMA {
        x.mul_add(y, acc)
    } else {
        x * y + acc
    }
}

#[inline(always)]
fn gemm_body<const FMA: bool, const MR: usize, const NR: usize>(
    c: &mut [f32],
    ldc: usize,
    (m, n, k): (usize, usize, usize),
    a: MatA,
    b: &[f32],
    ldb: usize,
) {
    let at = |r: usize, p: usize| a.a.get(a.off + r * a.rs + p * a.cs).copied().unwrap_or(0.0);
    let mut i = 0;
    while i + MR <= m {
        let mut j = 0;
        while j + NR <= n {
            let mut acc = [[0.0f32; NR]; MR];
            for p in 0..k {
                let Some(brow) = b.get(p * ldb + j..).and_then(|r| r.first_chunk::<NR>()) else {
                    continue;
                };
                for (r, accr) in acc.iter_mut().enumerate() {
                    let av = at(i + r, p);
                    for (q, x) in accr.iter_mut().enumerate() {
                        *x = madd::<FMA>(av, brow[q], *x);
                    }
                }
            }
            for (r, accr) in acc.iter().enumerate() {
                if let Some(row) = c.get_mut((i + r) * ldc + j..(i + r) * ldc + j + NR) {
                    for (y, x) in row.iter_mut().zip(accr) {
                        *y += x;
                    }
                }
            }
            j += NR;
        }
        // remaining columns
        for r in i..i + MR {
            gemm_scalar(c, ldc, r, j..n, k, a, b, ldb);
        }
        i += MR;
    }
    for r in i..m {
        gemm_scalar(c, ldc, r, 0..n, k, a, b, ldb);
    }
}

/// One row of [`gemm`] over the columns `cols`, without blocking.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn gemm_scalar(
    c: &mut [f32],
    ldc: usize,
    r: usize,
    cols: std::ops::Range<usize>,
    k: usize,
    a: MatA,
    b: &[f32],
    ldb: usize,
) {
    if cols.is_empty() {
        return;
    }
    for p in 0..k {
        let av = a.a.get(a.off + r * a.rs + p * a.cs).copied().unwrap_or(0.0);
        if av == 0.0 {
            continue;
        }
        let (Some(row), Some(brow)) = (
            c.get_mut(r * ldc + cols.start..r * ldc + cols.end),
            b.get(p * ldb + cols.start..p * ldb + cols.end),
        ) else {
            continue;
        };
        axpy(row, av, brow);
    }
}

/// `x` (T × d) with `pad` zero rows before and after.
fn padded(x: &[f32], d: usize, pad: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len() + 2 * pad * d];
    out[pad * d..pad * d + x.len()].copy_from_slice(x);
    out
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn uniform(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn normal(&mut self) -> f32 {
        let u1 = self.uniform().max(1e-7);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

impl CharCnn {
    /// A randomly initialized network.
    #[must_use]
    pub fn new(cfg: CnnConfig, seed: u64) -> Self {
        let cfg = CnnConfig {
            vocab: cfg.vocab.max(384),
            dim: cfg.dim.max(4),
            layers: cfg.layers.clamp(1, 12),
            slots: cfg.slots.clamp(1, 16),
        };
        let lay = Layout::new(cfg);
        let mut params = vec![0.0f32; lay.total];
        let mut rng = Rng(seed | 1);
        let d = lay.d;
        for p in params.iter_mut().take(cfg.vocab * d) {
            *p = rng.normal() * 0.1;
        }
        // He init, scaled down so the residual sum stays bounded.
        let std = (2.0 / (KERNEL * d) as f32).sqrt() / (cfg.layers as f32).sqrt();
        for l in 0..cfg.layers {
            for p in params.iter_mut().skip(lay.w(l)).take(KERNEL * d * d) {
                *p = rng.normal() * std;
            }
        }
        for p in params.iter_mut().skip(lay.head).take(d) {
            *p = rng.normal() * (1.0 / d as f32).sqrt();
        }
        Self { cfg, params }
    }

    /// The network's shape.
    #[must_use]
    pub fn config(&self) -> CnnConfig {
        self.cfg
    }

    /// Number of parameters.
    #[must_use]
    pub fn param_count(&self) -> usize {
        self.params.len()
    }

    /// Embedding ids of `chars` for a one-slot network.
    fn char_ids(&self, chars: &[char]) -> Vec<u32> {
        chars
            .iter()
            .map(|&c| u32::try_from(char_id(c, self.cfg.vocab)).unwrap_or(0))
            .collect()
    }

    /// Row of an id in the embedding table, `None` for an empty or unknown id.
    fn row(&self, id: u32) -> Option<usize> {
        let id = id as usize;
        (id < self.cfg.vocab).then_some(Layout::new(self.cfg).emb + id * self.cfg.dim)
    }

    fn forward(&self, ids: &[u32]) -> Trace {
        let lay = Layout::new(self.cfg);
        let slots = self.cfg.slots;
        let (d, t_len) = (lay.d, ids.len() / slots);
        let ids = ids[..t_len * slots].to_vec();
        let mut x = vec![0.0f32; t_len * d];
        for (t, pos) in ids.chunks_exact(slots).enumerate() {
            for &id in pos {
                if let Some(r) = self.row(id) {
                    axpy(&mut x[t * d..(t + 1) * d], 1.0, &self.params[r..r + d]);
                }
            }
        }
        let mut xs = vec![x];
        let mut zs = Vec::with_capacity(self.cfg.layers);
        for l in 0..self.cfg.layers {
            let dil = 1usize << l;
            let w = &self.params[lay.w(l)..lay.w(l) + KERNEL * d * d];
            let b = &self.params[lay.b(l)..lay.b(l) + d];
            let xin = &xs[l];
            let mut z = vec![0.0f32; t_len * d];
            for zt in z.chunks_mut(d) {
                zt.copy_from_slice(b);
            }
            // z[t] += Σ_k x[t + (k - 1) · dil] · W_k, W_k stored [in][out]
            let xp = padded(xin, d, dil);
            for k in 0..KERNEL {
                let a = MatA {
                    a: &xp,
                    off: k * dil * d,
                    rs: d,
                    cs: 1,
                };
                gemm(
                    &mut z,
                    d,
                    (t_len, d, d),
                    a,
                    &w[k * d * d..(k + 1) * d * d],
                    d,
                );
            }
            let mut next = xin.clone();
            for (n, &zv) in next.iter_mut().zip(&z) {
                if zv > 0.0 {
                    *n += zv;
                }
            }
            zs.push(z);
            xs.push(next);
        }
        let hw = &self.params[lay.head..lay.head + d];
        let hb = self.params[lay.head + d];
        let last = &xs[self.cfg.layers];
        let logits = (0..t_len)
            .map(|t| dot(hw, &last[t * d..(t + 1) * d]) + hb)
            .collect();
        Trace {
            ids,
            xs,
            zs,
            logits,
        }
    }

    /// Per-character logits (log-odds of a positive label) of a one-slot
    /// network; further slots, if any, stay empty.
    #[must_use]
    pub fn logits(&self, chars: &[char]) -> Vec<f32> {
        let slots = self.cfg.slots;
        let mut ids = Vec::with_capacity(chars.len() * slots);
        for id in self.char_ids(chars) {
            ids.push(id);
            ids.extend(std::iter::repeat_n(NONE, slots - 1));
        }
        self.logits_ids(&ids)
    }

    /// Per-position logits from embedding ids, `slots` per position.
    #[must_use]
    pub fn logits_ids(&self, ids: &[u32]) -> Vec<f32> {
        if ids.len() < self.cfg.slots {
            return Vec::new();
        }
        self.forward(ids).logits
    }

    /// Adds the gradient of the weighted logistic loss to `grad`; returns the loss.
    fn backward(&self, tr: &Trace, labels: &[u8], pos_weight: f32, grad: &mut [f32]) -> f32 {
        let lay = Layout::new(self.cfg);
        let (d, t_len) = (lay.d, tr.logits.len());
        let mut loss = 0.0f32;
        let mut dx = vec![0.0f32; t_len * d];
        let hw: Vec<f32> = self.params[lay.head..lay.head + d].to_vec();
        let last = &tr.xs[self.cfg.layers];
        for t in 0..t_len {
            let y = labels.get(t).copied().unwrap_or(0);
            if y == 2 {
                continue; // ignored position
            }
            let z = tr.logits[t];
            let p = 1.0 / (1.0 + (-z).exp());
            let (wgt, target) = if y == 1 {
                (pos_weight, 1.0)
            } else {
                (1.0, 0.0)
            };
            loss += wgt
                * if y == 1 {
                    -(p.max(1e-7)).ln()
                } else {
                    -((1.0 - p).max(1e-7)).ln()
                };
            let g = wgt * (p - target);
            axpy(
                &mut grad[lay.head..lay.head + d],
                g,
                &last[t * d..(t + 1) * d],
            );
            grad[lay.head + d] += g;
            axpy(&mut dx[t * d..(t + 1) * d], g, &hw);
        }
        for l in (0..self.cfg.layers).rev() {
            let dil = 1usize << l;
            let z = &tr.zs[l];
            let xin = &tr.xs[l];
            // dz = dx * relu'(z); dx stays (residual path)
            let mut dz = vec![0.0f32; t_len * d];
            for ((g, &zv), &dv) in dz.iter_mut().zip(z).zip(&dx) {
                if zv > 0.0 {
                    *g = dv;
                }
            }
            let (wo, bo) = (lay.w(l), lay.b(l));
            for dzt in dz.chunks(d) {
                axpy(&mut grad[bo..bo + d], 1.0, dzt);
            }
            let xp = padded(xin, d, dil);
            let mut dxp = vec![0.0f32; xp.len()];
            let mut wt = vec![0.0f32; d * d];
            for k in 0..KERNEL {
                let wk_off = wo + k * d * d;
                // dW_k[i][o] += Σ_t xp[t + k·dil][i] · dz[t][o]
                let a = MatA {
                    a: &xp,
                    off: k * dil * d,
                    rs: 1,
                    cs: d,
                };
                gemm(
                    &mut grad[wk_off..wk_off + d * d],
                    d,
                    (d, d, t_len),
                    a,
                    &dz,
                    d,
                );
                // dxp[t + k·dil][i] += Σ_o dz[t][o] · W_k[i][o]
                let wk = &self.params[wk_off..wk_off + d * d];
                for i in 0..d {
                    for o in 0..d {
                        wt[o * d + i] = wk[i * d + o];
                    }
                }
                let a = MatA {
                    a: &dz,
                    off: 0,
                    rs: d,
                    cs: 1,
                };
                let off = k * dil * d;
                gemm(&mut dxp[off..off + t_len * d], d, (t_len, d, d), a, &wt, d);
            }
            for (g, &v) in dx.iter_mut().zip(&dxp[dil * d..dil * d + t_len * d]) {
                *g += v;
            }
        }
        for (t, pos) in tr.ids.chunks_exact(self.cfg.slots).enumerate() {
            for &id in pos {
                if let Some(r) = self.row(id) {
                    axpy(&mut grad[r..r + d], 1.0, &dx[t * d..(t + 1) * d]);
                }
            }
        }
        loss
    }

    /// Trains a one-slot network on (characters, labels) samples; a label
    /// is 0, 1, or 2 to ignore the position. `log` gets one line per epoch.
    pub fn train(
        &mut self,
        samples: &[(Vec<char>, Vec<u8>)],
        cfg: TrainConfig,
        log: impl FnMut(&str),
    ) {
        let samples: Vec<(Vec<u32>, Vec<u8>)> = samples
            .iter()
            .map(|(c, l)| (self.char_ids(c), l.clone()))
            .collect();
        self.train_ids(&samples, cfg, log);
    }

    /// Trains on (embedding ids, labels) samples, `slots` ids per position.
    pub fn train_ids(
        &mut self,
        samples: &[(Vec<u32>, Vec<u8>)],
        cfg: TrainConfig,
        mut log: impl FnMut(&str),
    ) {
        let slots = self.cfg.slots;
        // cut long samples into windows
        let mut windows: Vec<(&[u32], &[u8])> = Vec::new();
        for (ids, l) in samples {
            let n = ids.len() / slots;
            let mut s = 0;
            while s < n {
                let e = (s + cfg.max_len.max(16)).min(n);
                windows.push((
                    &ids[s * slots..e * slots],
                    &l[s.min(l.len())..e.min(l.len())],
                ));
                s = e;
            }
        }
        let n_params = self.params.len();
        let mut m = vec![0.0f32; n_params];
        let mut v = vec![0.0f32; n_params];
        let mut rng = Rng(cfg.seed | 1);
        let mut order: Vec<usize> = (0..windows.len()).collect();
        let total_chars: usize = windows.iter().map(|w| w.0.len() / slots).sum();
        let steps_per_epoch = total_chars.div_ceil(cfg.batch_chars.max(1)).max(1);
        let total_steps = (steps_per_epoch * cfg.epochs.max(1)) as f32;
        let mut step = 0usize;
        let threads = cfg.threads.max(1);
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        for epoch in 0..cfg.epochs {
            for i in (1..order.len()).rev() {
                order.swap(i, (rng.next() as usize) % (i + 1));
            }
            let mut epoch_loss = 0.0f64;
            let mut epoch_n = 0usize;
            let mut idx = 0usize;
            while idx < order.len() {
                // one batch
                let mut batch: Vec<usize> = Vec::new();
                let mut chars = 0usize;
                while idx < order.len() && chars < cfg.batch_chars {
                    let w = order[idx];
                    chars += windows[w].0.len() / slots;
                    batch.push(w);
                    idx += 1;
                }
                let me = &*self;
                let parts: Vec<Vec<usize>> = (0..threads)
                    .map(|t| batch.iter().copied().skip(t).step_by(threads).collect())
                    .collect();
                let results: Vec<(Vec<f32>, f32)> = thread::scope(|sc| {
                    let hs: Vec<_> = parts
                        .iter()
                        .filter(|p| !p.is_empty())
                        .map(|p| {
                            let windows = &windows;
                            sc.spawn(move || {
                                let mut g = vec![0.0f32; n_params];
                                let mut loss = 0.0f32;
                                for &w in p {
                                    let (c, l) = windows[w];
                                    let tr = me.forward(c);
                                    loss += me.backward(&tr, l, cfg.pos_weight, &mut g);
                                }
                                (g, loss)
                            })
                        })
                        .collect();
                    hs.into_iter().filter_map(|h| h.join().ok()).collect()
                });
                let mut grad = vec![0.0f32; n_params];
                let mut loss = 0.0f32;
                for (g, l) in results {
                    axpy(&mut grad, 1.0, &g);
                    loss += l;
                }
                let scale = 1.0 / chars.max(1) as f32;
                let mut norm = 0.0f32;
                for g in &mut grad {
                    *g *= scale;
                    norm += *g * *g;
                }
                let norm = norm.sqrt();
                let clip = if norm > 1.0 { 1.0 / norm } else { 1.0 };
                step += 1;
                let lr = cfg.learning_rate * (1.0 - step as f32 / (total_steps + 1.0)).max(0.05);
                let (c1, c2) = (1.0 - b1.powi(step as i32), 1.0 - b2.powi(step as i32));
                for (((p, g), mi), vi) in self.params.iter_mut().zip(&grad).zip(&mut m).zip(&mut v)
                {
                    let g = g * clip;
                    *mi = b1 * *mi + (1.0 - b1) * g;
                    *vi = b2 * *vi + (1.0 - b2) * g * g;
                    *p -= lr * (*mi / c1) / ((*vi / c2).sqrt() + eps);
                }
                epoch_loss += f64::from(loss);
                epoch_n += chars;
            }
            log(&format!(
                "epoch {}/{}: loss {:.4} over {} chars",
                epoch + 1,
                cfg.epochs,
                epoch_loss / epoch_n.max(1) as f64,
                epoch_n
            ));
        }
    }

    /// Model bytes: magic, vocab, dim, layers, slots, then f32 parameters.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER + self.params.len() * 4);
        out.extend_from_slice(MAGIC);
        for v in [
            self.cfg.vocab,
            self.cfg.dim,
            self.cfg.layers,
            self.cfg.slots,
        ] {
            out.extend_from_slice(&u32::try_from(v).unwrap_or(0).to_le_bytes());
        }
        for p in &self.params {
            out.extend_from_slice(&p.to_le_bytes());
        }
        out
    }

    /// Parses `to_bytes` output at the start of `bytes`; returns the network
    /// and the number of bytes used.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] for a truncated or foreign file.
    pub fn from_bytes(bytes: &[u8]) -> Result<(Self, usize)> {
        let bad = |m: &str| Error::InvalidInput(format!("cnn model: {m}"));
        if bytes.get(..8) != Some(MAGIC.as_slice()) {
            return Err(bad("bad magic"));
        }
        let u = |o: usize| -> Result<usize> {
            bytes
                .get(o..o + 4)
                .and_then(|s| s.try_into().ok())
                .map(|b| u32::from_le_bytes(b) as usize)
                .ok_or_else(|| bad("truncated"))
        };
        let cfg = CnnConfig {
            vocab: u(8)?,
            dim: u(12)?,
            layers: u(16)?,
            slots: u(20)?,
        };
        if !(384..=1 << 16).contains(&cfg.vocab)
            || !(4..=512).contains(&cfg.dim)
            || !(1..=12).contains(&cfg.layers)
            || !(1..=16).contains(&cfg.slots)
        {
            return Err(bad("bad shape"));
        }
        let n = Layout::new(cfg).total;
        let end = HEADER + n * 4;
        let body = bytes.get(HEADER..end).ok_or_else(|| bad("truncated"))?;
        let params: Vec<f32> = body
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        if params.iter().any(|p| !p.is_finite()) {
            return Err(bad("non-finite weight"));
        }
        Ok((Self { cfg, params }, end))
    }

    /// Writes the model to `path`.
    ///
    /// # Errors
    /// I/O errors.
    pub fn save_to_file<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        fs::write(path, self.to_bytes()).map_err(Error::Io)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemm_matches_naive() {
        let mut rng = Rng(7);
        for (m, n, k) in [(7, 37, 5), (4, 16, 3), (9, 32, 17), (1, 3, 1), (19, 70, 9)] {
            let a: Vec<f32> = (0..(m + 2) * (k + 2)).map(|_| rng.normal()).collect();
            let b: Vec<f32> = (0..k * n).map(|_| rng.normal()).collect();
            // A(r, p) both row-major and transposed
            for (rs, cs) in [(k + 2, 1), (1, m + 2)] {
                let ma = MatA {
                    a: &a,
                    off: 1,
                    rs,
                    cs,
                };
                let mut c: Vec<f32> = (0..m * n).map(|i| i as f32).collect();
                let mut want = c.clone();
                gemm(&mut c, n, (m, n, k), ma, &b, n);
                gemm_body::<false, 4, 16>(&mut want, n, (m, n, k), ma, &b, n);
                for r in 0..m {
                    for q in 0..n {
                        let naive: f32 = (r * n + q) as f32
                            + (0..k)
                                .map(|p| a[1 + r * rs + p * cs] * b[p * n + q])
                                .sum::<f32>();
                        assert!((c[r * n + q] - naive).abs() < 1e-3, "{m}x{n}x{k}");
                        assert!((want[r * n + q] - naive).abs() < 1e-3);
                    }
                }
            }
        }
    }

    #[test]
    fn gradient_matches_finite_differences() {
        let cfg = CnnConfig {
            vocab: 384,
            dim: 16,
            layers: 2,
            slots: 2,
        };
        let mut net = CharCnn::new(cfg, 3);
        let chars: Vec<char> = "กขค ab".chars().collect();
        // slot 1: a feature on some positions (rows 300, 301), empty elsewhere
        let feats = [300, NONE, 301, 300, NONE, 301];
        let chars: Vec<u32> = net
            .char_ids(&chars)
            .into_iter()
            .zip(feats)
            .flat_map(|(c, f)| [c, f])
            .collect();
        let labels = vec![0, 1, 0, 2, 0, 1];
        let tr = net.forward(&chars);
        let mut grad = vec![0.0f32; net.params.len()];
        net.backward(&tr, &labels, 2.0, &mut grad);
        let lay = Layout::new(net.cfg);
        let probe = [
            lay.w(0) + 5,
            lay.w(1) + 17,
            lay.b(0) + 1,
            lay.head + 2,
            lay.head + 4,
            128 * 16 + 1,
            300 * 16 + 2,
        ];
        for &i in &probe {
            let orig = net.params[i];
            let h = 1e-3;
            net.params[i] = orig + h;
            let mut g = vec![0.0; grad.len()];
            let lp = net.backward(&net.forward(&chars), &labels, 2.0, &mut g);
            net.params[i] = orig - h;
            let lm = net.backward(&net.forward(&chars), &labels, 2.0, &mut g);
            net.params[i] = orig;
            let num = (lp - lm) / (2.0 * h);
            assert!(
                (num - grad[i]).abs() < 2e-2 + 0.05 * num.abs(),
                "param {i}: {num} vs {}",
                grad[i]
            );
        }
    }

    #[test]
    fn learns_a_simple_rule_and_roundtrips() {
        // label: a character right before a space
        let texts = ["ab cd ef", "abc de f", "a bc def", "gh ij kl"];
        let samples: Vec<(Vec<char>, Vec<u8>)> = texts
            .iter()
            .map(|t| {
                let c: Vec<char> = t.chars().collect();
                let l = (0..c.len())
                    .map(|i| u8::from(c.get(i + 1) == Some(&' ')))
                    .collect();
                (c, l)
            })
            .collect();
        let mut net = CharCnn::new(
            CnnConfig {
                vocab: 384,
                dim: 8,
                layers: 2,
                slots: 1,
            },
            1,
        );
        let tc = TrainConfig {
            epochs: 300,
            batch_chars: 64,
            threads: 2,
            learning_rate: 1e-2,
            ..TrainConfig::default()
        };
        net.train(&samples, tc, |_| {});
        let c: Vec<char> = "xy zw".chars().collect();
        let lg = net.logits(&c);
        assert!(lg[1] > 0.0 && lg[0] < 0.0 && lg[4] < 0.0, "{lg:?}");
        let (back, used) = CharCnn::from_bytes(&net.to_bytes()).expect("roundtrip");
        assert_eq!(used, net.to_bytes().len());
        assert_eq!(back.logits(&c), lg);
        assert!(CharCnn::from_bytes(&net.to_bytes()[..30]).is_err());
    }
}
