//! BERT-style transformer encoder in pure Rust (std only): import from a
//! Hugging Face checkpoint (safetensors, BERT / XLM-R layout, SentencePiece
//! Unigram tokenizer), optional vocabulary pruning, inference, and
//! fine-tuning of a per-token classifier head with hand-written backprop
//! (AdamW, warmup + linear decay, thread-parallel batches).
//!
//! The head gives `labels` logits per token: one logit is a binary decision
//! (label 0 or 1), more are classes (softmax). [`IGNORE`] marks a token
//! without a label.

use std::fs;
use std::path::Path;
use std::thread;

use crate::error::{Error, Result};
use crate::json::Json;
use crate::nn::{axpy, gemm, MatA, Rng};
use crate::spm::{Token, Unigram};

const MAGIC: &[u8; 8] = b"TNLPBRT1";
/// The same layout with 8-bit weights: blocks of [`Q8_BLOCK`] values, each an
/// f32 scale then one signed byte per value.
const MAGIC_Q8: &[u8; 8] = b"TNLPBRQ8";
const Q8_BLOCK: usize = 32;
/// Label of a token that is not trained on.
pub const IGNORE: u8 = 255;

/// Shape of a [`Bert`] model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BertConfig {
    pub vocab: usize,
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub inter: usize,
    pub max_pos: usize,
    /// Logits per token of the head.
    pub labels: usize,
}

/// Fine-tuning settings for [`Bert::train`].
#[derive(Debug, Clone, Copy)]
pub struct BertTrainConfig {
    pub epochs: usize,
    pub learning_rate: f32,
    /// Learning rate of the head (new weights learn faster).
    pub head_learning_rate: f32,
    pub weight_decay: f32,
    /// Sequences per optimizer step.
    pub batch: usize,
    /// Fraction of steps with a rising learning rate.
    pub warmup: f32,
    /// Loss weight of label 1 in a binary head.
    pub pos_weight: f32,
    pub threads: usize,
    pub seed: u64,
    /// Optimizer steps already done (resuming from a checkpoint): their
    /// batches are skipped and the schedule continues from there.
    pub start_step: usize,
    /// Call the checkpoint function every this many steps (0: never).
    pub checkpoint_every: usize,
}

impl Default for BertTrainConfig {
    fn default() -> Self {
        Self {
            epochs: 2,
            learning_rate: 5e-5,
            head_learning_rate: 1e-3,
            weight_decay: 0.01,
            batch: 16,
            warmup: 0.06,
            pos_weight: 1.0,
            threads: thread::available_parallelism().map_or(1, |n| n.get()),
            seed: 1,
            start_step: 0,
            checkpoint_every: 0,
        }
    }
}

/// Offsets of one layer's tensors in the flat parameter vector.
#[derive(Debug, Clone, Copy)]
struct LayerOff {
    q_w: usize,
    q_b: usize,
    k_w: usize,
    k_b: usize,
    v_w: usize,
    v_b: usize,
    o_w: usize,
    o_b: usize,
    ln1_g: usize,
    ln1_b: usize,
    i_w: usize,
    i_b: usize,
    f_w: usize,
    f_b: usize,
    ln2_g: usize,
    ln2_b: usize,
}

/// Offsets of all tensors. Weights are stored `[in][out]`.
#[derive(Debug, Clone)]
struct Lay {
    word: usize,
    pos: usize,
    typ: usize,
    eln_g: usize,
    eln_b: usize,
    layers: Vec<LayerOff>,
    head_w: usize,
    head_b: usize,
    total: usize,
}

impl Lay {
    fn new(c: BertConfig) -> Self {
        let (h, i) = (c.hidden, c.inter);
        let mut o = 0usize;
        let mut take = |n: usize| {
            let at = o;
            o += n;
            at
        };
        let word = take(c.vocab * h);
        let pos = take(c.max_pos * h);
        let typ = take(h);
        let eln_g = take(h);
        let eln_b = take(h);
        let layers = (0..c.layers)
            .map(|_| LayerOff {
                q_w: take(h * h),
                q_b: take(h),
                k_w: take(h * h),
                k_b: take(h),
                v_w: take(h * h),
                v_b: take(h),
                o_w: take(h * h),
                o_b: take(h),
                ln1_g: take(h),
                ln1_b: take(h),
                i_w: take(h * i),
                i_b: take(i),
                f_w: take(i * h),
                f_b: take(h),
                ln2_g: take(h),
                ln2_b: take(h),
            })
            .collect();
        let head_w = take(h * c.labels);
        let head_b = take(c.labels);
        Self {
            word,
            pos,
            typ,
            eln_g,
            eln_b,
            layers,
            head_w,
            head_b,
            total: o,
        }
    }
}

/// A transformer encoder with a per-token head and its tokenizer.
#[derive(Debug, Clone)]
pub struct Bert {
    cfg: BertConfig,
    eps: f32,
    params: Vec<f32>,
    vocab: Unigram,
    bos: u32,
    eos: u32,
}

/// Activations of one layer, kept for backprop.
struct LayerTrace {
    x_in: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    /// heads × T × T
    probs: Vec<f32>,
    ctx: Vec<f32>,
    xhat1: Vec<f32>,
    rstd1: Vec<f32>,
    x1: Vec<f32>,
    u: Vec<f32>,
    g: Vec<f32>,
    xhat2: Vec<f32>,
    rstd2: Vec<f32>,
}

struct Trace {
    ids: Vec<u32>,
    xhat0: Vec<f32>,
    rstd0: Vec<f32>,
    layers: Vec<LayerTrace>,
    out: Vec<f32>,
    logits: Vec<f32>,
}

/// erf with |error| < 1.2e-7 (Numerical Recipes' erfc approximation).
fn erf(x: f32) -> f32 {
    let z = f64::from(x.abs());
    let t = 1.0 / (1.0 + 0.5 * z);
    let p = -z * z - 1.265_512_23
        + t * (1.000_023_68
            + t * (0.374_091_96
                + t * (0.096_784_18
                    + t * (-0.186_288_06
                        + t * (0.278_868_07
                            + t * (-1.135_203_98
                                + t * (1.488_515_87 + t * (-0.822_152_23 + t * 0.170_872_77))))))));
    let r = (1.0 - t * p.exp()) as f32;
    if x >= 0.0 {
        r
    } else {
        -r
    }
}

fn gelu(u: f32) -> f32 {
    0.5 * u * (1.0 + erf(u * std::f32::consts::FRAC_1_SQRT_2))
}

fn gelu_grad(u: f32) -> f32 {
    let cdf = 0.5 * (1.0 + erf(u * std::f32::consts::FRAC_1_SQRT_2));
    let pdf = (-0.5 * u * u).exp() * 0.398_942_3;
    cdf + u * pdf
}

/// y (T × dout) = x (T × din) · W (din × dout) + b.
fn linear(x: &[f32], t: usize, din: usize, dout: usize, w: &[f32], b: &[f32]) -> Vec<f32> {
    let mut y = vec![0.0f32; t * dout];
    for row in y.chunks_mut(dout) {
        row.copy_from_slice(b);
    }
    let a = MatA {
        a: x,
        off: 0,
        rs: din,
        cs: 1,
    };
    gemm(&mut y, dout, (t, dout, din), a, w, dout);
    y
}

/// Backward of [`linear`]: adds dW, db; returns dx.
#[allow(clippy::too_many_arguments)]
fn linear_back(
    x: &[f32],
    dy: &[f32],
    (t, din, dout): (usize, usize, usize),
    w: &[f32],
    gw: &mut [f32],
    gb: &mut [f32],
) -> Vec<f32> {
    for row in dy.chunks(dout) {
        axpy(gb, 1.0, row);
    }
    let a = MatA {
        a: x,
        off: 0,
        rs: 1,
        cs: din,
    };
    gemm(gw, dout, (din, dout, t), a, dy, dout);
    let mut wt = vec![0.0f32; din * dout];
    for i in 0..din {
        for o in 0..dout {
            wt[o * din + i] = w[i * dout + o];
        }
    }
    let mut dx = vec![0.0f32; t * din];
    let a = MatA {
        a: dy,
        off: 0,
        rs: dout,
        cs: 1,
    };
    gemm(&mut dx, din, (t, din, dout), a, &wt, din);
    dx
}

/// Layer norm over rows of width `h`: (y, x̂, 1/σ).
fn layer_norm(
    x: &[f32],
    h: usize,
    g: &[f32],
    b: &[f32],
    eps: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let t = x.len() / h;
    let mut y = vec![0.0f32; x.len()];
    let mut xhat = vec![0.0f32; x.len()];
    let mut rstd = vec![0.0f32; t];
    for r in 0..t {
        let row = &x[r * h..(r + 1) * h];
        let mean = row.iter().sum::<f32>() / h as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / h as f32;
        let rs = 1.0 / (var + eps).sqrt();
        rstd[r] = rs;
        for j in 0..h {
            let xh = (row[j] - mean) * rs;
            xhat[r * h + j] = xh;
            y[r * h + j] = xh * g[j] + b[j];
        }
    }
    (y, xhat, rstd)
}

/// Backward of [`layer_norm`]: adds dγ, dβ; returns dx.
fn layer_norm_back(
    dy: &[f32],
    xhat: &[f32],
    rstd: &[f32],
    g: &[f32],
    gg: &mut [f32],
    gb: &mut [f32],
) -> Vec<f32> {
    let h = g.len();
    let mut dx = vec![0.0f32; dy.len()];
    for (r, &rs) in rstd.iter().enumerate() {
        let dyr = &dy[r * h..(r + 1) * h];
        let xr = &xhat[r * h..(r + 1) * h];
        let mut m1 = 0.0f32;
        let mut m2 = 0.0f32;
        for j in 0..h {
            let d = dyr[j] * g[j];
            m1 += d;
            m2 += d * xr[j];
            gg[j] += dyr[j] * xr[j];
            gb[j] += dyr[j];
        }
        m1 /= h as f32;
        m2 /= h as f32;
        for j in 0..h {
            dx[r * h + j] = rs * (dyr[j] * g[j] - m1 - xr[j] * m2);
        }
    }
    dx
}

/// Columns `h*dh..(h+1)*dh` of a T × H matrix, contiguous (T × dh).
fn head_slice(x: &[f32], t: usize, hid: usize, h: usize, dh: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(t * dh);
    for r in 0..t {
        out.extend_from_slice(&x[r * hid + h * dh..r * hid + (h + 1) * dh]);
    }
    out
}

/// Transpose of an r × c matrix.
fn transpose(x: &[f32], r: usize, c: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; r * c];
    for i in 0..r {
        for j in 0..c {
            out[j * r + i] = x[i * c + j];
        }
    }
    out
}

fn mat(a: &[f32], rs: usize, cs: usize) -> MatA<'_> {
    MatA { a, off: 0, rs, cs }
}

impl Bert {
    /// A randomly initialized model (for tests and training from scratch).
    #[must_use]
    pub fn random(cfg: BertConfig, vocab: Unigram, seed: u64) -> Self {
        let lay = Lay::new(cfg);
        let mut params = vec![0.0f32; lay.total];
        let mut rng = Rng(seed | 1);
        for p in &mut params {
            *p = rng.normal() * 0.02;
        }
        for l in &lay.layers {
            params[l.ln1_g..l.ln1_g + cfg.hidden].fill(1.0);
            params[l.ln2_g..l.ln2_g + cfg.hidden].fill(1.0);
        }
        params[lay.eln_g..lay.eln_g + cfg.hidden].fill(1.0);
        Self::assemble(cfg, 1e-12, params, vocab)
    }

    fn assemble(cfg: BertConfig, eps: f32, params: Vec<f32>, vocab: Unigram) -> Self {
        let bos = vocab.id("<s>").or_else(|| find(&vocab, "<s>")).unwrap_or(0);
        let eos = vocab
            .id("</s>")
            .or_else(|| find(&vocab, "</s>"))
            .unwrap_or(2);
        Self {
            cfg,
            eps,
            params,
            vocab,
            bos,
            eos,
        }
    }

    /// Imports a Hugging Face checkpoint directory (`config.json`,
    /// `model.safetensors`, `tokenizer.json`; BERT or XLM-R names) with a
    /// new head of `labels` logits. With `keep`, only those piece ids stay in
    /// the vocabulary (the control pieces always stay), shrinking the model.
    ///
    /// # Errors
    /// I/O errors or an unsupported checkpoint.
    pub fn from_hf_dir<P: AsRef<Path>>(
        dir: P,
        labels: usize,
        keep: Option<&[u32]>,
        seed: u64,
    ) -> Result<Self> {
        let dir = dir.as_ref();
        let read = |n: &str| fs::read_to_string(dir.join(n)).map_err(Error::Io);
        let bad = |m: String| Error::InvalidInput(format!("checkpoint: {m}"));
        let conf = Json::parse(&read("config.json")?)?;
        let num = |k: &str| {
            conf.get(k)
                .and_then(Json::as_usize)
                .ok_or_else(|| bad(format!("config {k}")))
        };
        let roberta = conf.get("model_type").and_then(Json::as_str) == Some("xlm-roberta");
        let full_vocab = Unigram::from_tokenizer_json(&read("tokenizer.json")?)?;
        // the vocabulary rows to keep, control pieces first
        let mut rows: Vec<u32> = Vec::new();
        let (pieces, scores, unk) = full_vocab.parts();
        match keep {
            Some(k) => {
                let mut want = vec![false; pieces.len()];
                for &i in k {
                    if let Some(w) = want.get_mut(i as usize) {
                        *w = true;
                    }
                }
                for (i, p) in pieces.iter().enumerate() {
                    if (p.starts_with('<') && p.ends_with('>')) || want[i] || i as u32 == unk {
                        rows.push(i as u32);
                    }
                }
            }
            None => rows = (0..pieces.len() as u32).collect(),
        }
        let new_unk = rows.iter().position(|&r| r == unk).unwrap_or(0);
        let vocab = Unigram::new(
            rows.iter().map(|&r| pieces[r as usize].clone()).collect(),
            rows.iter().map(|&r| scores[r as usize]).collect(),
            u32::try_from(new_unk).unwrap_or(0),
        )?;
        let pos_off = if roberta { 2 } else { 0 };
        let cfg = BertConfig {
            vocab: rows.len(),
            hidden: num("hidden_size")?,
            layers: num("num_hidden_layers")?,
            heads: num("num_attention_heads")?,
            inter: num("intermediate_size")?,
            max_pos: num("max_position_embeddings")? - pos_off,
            labels: labels.max(1),
        };
        if !cfg.hidden.is_multiple_of(cfg.heads) {
            return Err(bad("hidden size not divisible by heads".into()));
        }
        let eps = conf
            .get("layer_norm_eps")
            .and_then(Json::as_f64)
            .unwrap_or(1e-12) as f32;
        let st = SafeTensors::read(&dir.join("model.safetensors"))?;
        let mut m = Self::random(cfg, vocab, seed);
        m.eps = eps;
        let lay = Lay::new(cfg);
        let h = cfg.hidden;
        let get = |name: &str| -> Result<(Vec<f32>, Vec<usize>)> {
            for prefix in ["", "bert.", "roberta.", "model."] {
                if let Some(t) = st.tensor(&format!("{prefix}{name}"))? {
                    return Ok(t);
                }
            }
            Err(bad(format!("missing tensor {name}")))
        };
        let p = &mut m.params;
        let (we, shape) = get("embeddings.word_embeddings.weight")?;
        if shape.get(1) != Some(&h) {
            return Err(bad("embedding width".into()));
        }
        for (new, &old) in rows.iter().enumerate() {
            let src = we
                .get(old as usize * h..(old as usize + 1) * h)
                .ok_or_else(|| bad("embedding rows".into()))?;
            p[lay.word + new * h..lay.word + (new + 1) * h].copy_from_slice(src);
        }
        let (pe, _) = get("embeddings.position_embeddings.weight")?;
        let pe = pe
            .get(pos_off * h..(pos_off + cfg.max_pos) * h)
            .ok_or_else(|| bad("position rows".into()))?;
        p[lay.pos..lay.pos + cfg.max_pos * h].copy_from_slice(pe);
        let copy = |p: &mut Vec<f32>,
                    at: usize,
                    name: &str,
                    transpose_to: Option<(usize, usize)>|
         -> Result<()> {
            let (t, _) = get(name)?;
            match transpose_to {
                // PyTorch Linear weight is [out][in]; store [in][out]
                Some((din, dout)) => {
                    if t.len() != din * dout {
                        return Err(bad(format!("shape of {name}")));
                    }
                    for o in 0..dout {
                        for i in 0..din {
                            p[at + i * dout + o] = t[o * din + i];
                        }
                    }
                }
                None => {
                    let dst = p
                        .get_mut(at..at + t.len())
                        .ok_or_else(|| bad(format!("size of {name}")))?;
                    dst.copy_from_slice(&t);
                }
            }
            Ok(())
        };
        let (tt, _) = get("embeddings.token_type_embeddings.weight")?;
        p[lay.typ..lay.typ + h]
            .copy_from_slice(tt.get(..h).ok_or_else(|| bad("token types".into()))?);
        copy(p, lay.eln_g, "embeddings.LayerNorm.weight", None)?;
        copy(p, lay.eln_b, "embeddings.LayerNorm.bias", None)?;
        for (l, o) in lay.layers.iter().enumerate() {
            let n = |s: &str| format!("encoder.layer.{l}.{s}");
            copy(p, o.q_w, &n("attention.self.query.weight"), Some((h, h)))?;
            copy(p, o.q_b, &n("attention.self.query.bias"), None)?;
            copy(p, o.k_w, &n("attention.self.key.weight"), Some((h, h)))?;
            copy(p, o.k_b, &n("attention.self.key.bias"), None)?;
            copy(p, o.v_w, &n("attention.self.value.weight"), Some((h, h)))?;
            copy(p, o.v_b, &n("attention.self.value.bias"), None)?;
            copy(p, o.o_w, &n("attention.output.dense.weight"), Some((h, h)))?;
            copy(p, o.o_b, &n("attention.output.dense.bias"), None)?;
            copy(p, o.ln1_g, &n("attention.output.LayerNorm.weight"), None)?;
            copy(p, o.ln1_b, &n("attention.output.LayerNorm.bias"), None)?;
            copy(
                p,
                o.i_w,
                &n("intermediate.dense.weight"),
                Some((h, cfg.inter)),
            )?;
            copy(p, o.i_b, &n("intermediate.dense.bias"), None)?;
            copy(p, o.f_w, &n("output.dense.weight"), Some((cfg.inter, h)))?;
            copy(p, o.f_b, &n("output.dense.bias"), None)?;
            copy(p, o.ln2_g, &n("output.LayerNorm.weight"), None)?;
            copy(p, o.ln2_b, &n("output.LayerNorm.bias"), None)?;
        }
        // a trained token-classification head when the checkpoint has one
        // with as many labels, else a fresh, small one
        let trained = st
            .tensor("classifier.weight")?
            .is_some_and(|(_, shape)| shape == [cfg.labels, h]);
        if trained {
            copy(p, lay.head_w, "classifier.weight", Some((h, cfg.labels)))?;
            if st.tensor("classifier.bias")?.is_some() {
                copy(p, lay.head_b, "classifier.bias", None)?;
            } else {
                p[lay.head_b..lay.head_b + cfg.labels].fill(0.0);
            }
        } else {
            let mut rng = Rng(seed | 1);
            for w in &mut p[lay.head_w..lay.head_w + h * cfg.labels] {
                *w = rng.normal() * 0.02;
            }
            p[lay.head_b..lay.head_b + cfg.labels].fill(0.0);
        }
        Ok(m)
    }

    /// The model's shape.
    #[must_use]
    pub fn config(&self) -> BertConfig {
        self.cfg
    }

    /// Number of parameters.
    #[must_use]
    pub fn param_count(&self) -> usize {
        self.params.len()
    }

    /// The tokenizer.
    #[must_use]
    pub fn vocab(&self) -> &Unigram {
        &self.vocab
    }

    /// Tokens of `text` (without the `<s>` / `</s>` the model adds).
    #[must_use]
    pub fn tokenize(&self, text: &str) -> Vec<Token> {
        self.vocab.encode(text)
    }

    /// Model input for token ids: `<s>` ids `</s>`.
    #[must_use]
    pub fn wrap(&self, ids: &[u32]) -> Vec<u32> {
        let mut out = Vec::with_capacity(ids.len() + 2);
        out.push(self.bos);
        out.extend_from_slice(ids);
        out.push(self.eos);
        out
    }

    /// Longest input in tokens, `<s>` and `</s>` included.
    #[must_use]
    pub fn max_len(&self) -> usize {
        self.cfg.max_pos
    }

    fn forward(&self, ids: &[u32], keep_trace: bool) -> Trace {
        let c = self.cfg;
        let lay = Lay::new(c);
        let (h, t) = (c.hidden, ids.len().min(c.max_pos));
        let ids = ids[..t].to_vec();
        let p = &self.params;
        let mut x = vec![0.0f32; t * h];
        for (r, &id) in ids.iter().enumerate() {
            let row = &mut x[r * h..(r + 1) * h];
            let w = lay.word + (id as usize).min(c.vocab - 1) * h;
            row.copy_from_slice(&p[w..w + h]);
            axpy(row, 1.0, &p[lay.pos + r * h..lay.pos + (r + 1) * h]);
            axpy(row, 1.0, &p[lay.typ..lay.typ + h]);
        }
        let (mut x, xhat0, rstd0) = layer_norm(
            &x,
            h,
            &p[lay.eln_g..lay.eln_g + h],
            &p[lay.eln_b..lay.eln_b + h],
            self.eps,
        );
        let mut traces = Vec::new();
        let (nh, dh) = (c.heads, h / c.heads);
        let scale = 1.0 / (dh as f32).sqrt();
        for o in &lay.layers {
            let q = linear(&x, t, h, h, &p[o.q_w..o.q_w + h * h], &p[o.q_b..o.q_b + h]);
            let k = linear(&x, t, h, h, &p[o.k_w..o.k_w + h * h], &p[o.k_b..o.k_b + h]);
            let v = linear(&x, t, h, h, &p[o.v_w..o.v_w + h * h], &p[o.v_b..o.v_b + h]);
            let mut probs = vec![0.0f32; nh * t * t];
            let mut ctx = vec![0.0f32; t * h];
            for hh in 0..nh {
                let qh = head_slice(&q, t, h, hh, dh);
                let kt = transpose(&head_slice(&k, t, h, hh, dh), t, dh);
                let vh = head_slice(&v, t, h, hh, dh);
                let s = &mut probs[hh * t * t..(hh + 1) * t * t];
                gemm(s, t, (t, t, dh), mat(&qh, dh, 1), &kt, t);
                for row in s.chunks_mut(t) {
                    let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) * scale;
                    let mut sum = 0.0;
                    for v in row.iter_mut() {
                        *v = (*v * scale - mx).exp();
                        sum += *v;
                    }
                    for v in row.iter_mut() {
                        *v /= sum;
                    }
                }
                let mut ch = vec![0.0f32; t * dh];
                gemm(&mut ch, dh, (t, dh, t), mat(s, t, 1), &vh, dh);
                for r in 0..t {
                    ctx[r * h + hh * dh..r * h + (hh + 1) * dh]
                        .copy_from_slice(&ch[r * dh..(r + 1) * dh]);
                }
            }
            let mut h1 = linear(
                &ctx,
                t,
                h,
                h,
                &p[o.o_w..o.o_w + h * h],
                &p[o.o_b..o.o_b + h],
            );
            axpy(&mut h1, 1.0, &x);
            let (x1, xhat1, rstd1) = layer_norm(
                &h1,
                h,
                &p[o.ln1_g..o.ln1_g + h],
                &p[o.ln1_b..o.ln1_b + h],
                self.eps,
            );
            let u = linear(
                &x1,
                t,
                h,
                c.inter,
                &p[o.i_w..o.i_w + h * c.inter],
                &p[o.i_b..o.i_b + c.inter],
            );
            let g: Vec<f32> = u.iter().map(|&v| gelu(v)).collect();
            let mut h2 = linear(
                &g,
                t,
                c.inter,
                h,
                &p[o.f_w..o.f_w + c.inter * h],
                &p[o.f_b..o.f_b + h],
            );
            axpy(&mut h2, 1.0, &x1);
            let (x2, xhat2, rstd2) = layer_norm(
                &h2,
                h,
                &p[o.ln2_g..o.ln2_g + h],
                &p[o.ln2_b..o.ln2_b + h],
                self.eps,
            );
            if keep_trace {
                traces.push(LayerTrace {
                    x_in: x,
                    q,
                    k,
                    v,
                    probs,
                    ctx,
                    xhat1,
                    rstd1,
                    x1,
                    u,
                    g,
                    xhat2,
                    rstd2,
                });
            }
            x = x2;
        }
        let logits = linear(
            &x,
            t,
            h,
            c.labels,
            &p[lay.head_w..lay.head_w + h * c.labels],
            &p[lay.head_b..lay.head_b + c.labels],
        );
        Trace {
            ids,
            xhat0,
            rstd0,
            layers: traces,
            out: x,
            logits,
        }
    }

    /// Final hidden states (T × hidden) of a model input.
    #[must_use]
    pub fn hidden_states(&self, ids: &[u32]) -> Vec<f32> {
        self.forward(ids, false).out
    }

    /// Head logits (T × labels) of a model input (at most [`max_len`](Self::max_len) ids).
    #[must_use]
    pub fn logits(&self, ids: &[u32]) -> Vec<f32> {
        if ids.is_empty() {
            return Vec::new();
        }
        self.forward(ids, false).logits
    }

    /// Loss of the head over `labels` (one per input id) and its gradient
    /// added to `grad`.
    fn backward(&self, tr: &Trace, labels: &[u8], pos_weight: f32, grad: &mut [f32]) -> f32 {
        let c = self.cfg;
        let lay = Lay::new(c);
        let (h, t, nl) = (c.hidden, tr.ids.len(), c.labels);
        let p = &self.params;
        // head
        let mut dlog = vec![0.0f32; t * nl];
        let mut loss = 0.0f32;
        for r in 0..t {
            let y = labels.get(r).copied().unwrap_or(IGNORE);
            if y == IGNORE {
                continue;
            }
            let z = &tr.logits[r * nl..(r + 1) * nl];
            if nl == 1 {
                let pr = 1.0 / (1.0 + (-z[0]).exp());
                let (w, target) = if y == 1 {
                    (pos_weight, 1.0)
                } else {
                    (1.0, 0.0)
                };
                loss += -w
                    * if y == 1 {
                        pr.max(1e-7).ln()
                    } else {
                        (1.0 - pr).max(1e-7).ln()
                    };
                dlog[r] = w * (pr - target);
            } else {
                let mx = z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sum: f32 = z.iter().map(|v| (v - mx).exp()).sum();
                let y = (y as usize).min(nl - 1);
                loss += -(z[y] - mx - sum.ln());
                for j in 0..nl {
                    dlog[r * nl + j] = (z[j] - mx).exp() / sum - f32::from(u8::from(j == y));
                }
            }
        }
        let (gw, rest) = grad.split_at_mut(lay.head_b);
        let mut dx = linear_back(
            &tr.out,
            &dlog,
            (t, h, nl),
            &p[lay.head_w..lay.head_w + h * nl],
            &mut gw[lay.head_w..],
            &mut rest[..nl],
        );
        let (nh, dh) = (c.heads, h / c.heads);
        let scale = 1.0 / (dh as f32).sqrt();
        for (o, lt) in lay.layers.iter().zip(&tr.layers).rev() {
            // x2 = LN2(x1 + F(G(I(x1))))
            let (g_lo, g_hi) = grad.split_at_mut(o.ln2_b);
            let dh2 = layer_norm_back(
                &dx,
                &lt.xhat2,
                &lt.rstd2,
                &p[o.ln2_g..o.ln2_g + h],
                &mut g_lo[o.ln2_g..],
                &mut g_hi[..h],
            );
            let (g_lo, g_hi) = grad.split_at_mut(o.f_b);
            let dg = linear_back(
                &lt.g,
                &dh2,
                (t, c.inter, h),
                &p[o.f_w..o.f_w + c.inter * h],
                &mut g_lo[o.f_w..],
                &mut g_hi[..h],
            );
            let du: Vec<f32> = dg
                .iter()
                .zip(&lt.u)
                .map(|(&d, &u)| d * gelu_grad(u))
                .collect();
            let (g_lo, g_hi) = grad.split_at_mut(o.i_b);
            let mut dx1 = linear_back(
                &lt.x1,
                &du,
                (t, h, c.inter),
                &p[o.i_w..o.i_w + h * c.inter],
                &mut g_lo[o.i_w..],
                &mut g_hi[..c.inter],
            );
            axpy(&mut dx1, 1.0, &dh2);
            // x1 = LN1(x + O(attn))
            let (g_lo, g_hi) = grad.split_at_mut(o.ln1_b);
            let dh1 = layer_norm_back(
                &dx1,
                &lt.xhat1,
                &lt.rstd1,
                &p[o.ln1_g..o.ln1_g + h],
                &mut g_lo[o.ln1_g..],
                &mut g_hi[..h],
            );
            let (g_lo, g_hi) = grad.split_at_mut(o.o_b);
            let dctx = linear_back(
                &lt.ctx,
                &dh1,
                (t, h, h),
                &p[o.o_w..o.o_w + h * h],
                &mut g_lo[o.o_w..],
                &mut g_hi[..h],
            );
            let mut dq = vec![0.0f32; t * h];
            let mut dk = vec![0.0f32; t * h];
            let mut dv = vec![0.0f32; t * h];
            for hh in 0..nh {
                let pr = &lt.probs[hh * t * t..(hh + 1) * t * t];
                let dch = head_slice(&dctx, t, h, hh, dh);
                let qh = head_slice(&lt.q, t, h, hh, dh);
                let kh = head_slice(&lt.k, t, h, hh, dh);
                let vt = transpose(&head_slice(&lt.v, t, h, hh, dh), t, dh);
                // dV = Pᵀ dC
                let mut dvh = vec![0.0f32; t * dh];
                gemm(&mut dvh, dh, (t, dh, t), mat(pr, 1, t), &dch, dh);
                // dP = dC Vᵀ, dS = P ⊙ (dP − rowsum(dP ⊙ P)) · scale
                let mut ds = vec![0.0f32; t * t];
                gemm(&mut ds, t, (t, t, dh), mat(&dch, dh, 1), &vt, t);
                for r in 0..t {
                    let (prow, drow) = (&pr[r * t..(r + 1) * t], &mut ds[r * t..(r + 1) * t]);
                    let dot: f32 = prow.iter().zip(drow.iter()).map(|(a, b)| a * b).sum();
                    for (d, &pv) in drow.iter_mut().zip(prow) {
                        *d = pv * (*d - dot) * scale;
                    }
                }
                let mut dqh = vec![0.0f32; t * dh];
                gemm(&mut dqh, dh, (t, dh, t), mat(&ds, t, 1), &kh, dh);
                let mut dkh = vec![0.0f32; t * dh];
                gemm(&mut dkh, dh, (t, dh, t), mat(&ds, 1, t), &qh, dh);
                for r in 0..t {
                    let at = r * h + hh * dh;
                    dq[at..at + dh].copy_from_slice(&dqh[r * dh..(r + 1) * dh]);
                    dk[at..at + dh].copy_from_slice(&dkh[r * dh..(r + 1) * dh]);
                    dv[at..at + dh].copy_from_slice(&dvh[r * dh..(r + 1) * dh]);
                }
            }
            let mut dxin = dh1;
            for (w, b, d) in [
                (o.q_w, o.q_b, &dq),
                (o.k_w, o.k_b, &dk),
                (o.v_w, o.v_b, &dv),
            ] {
                let (g_lo, g_hi) = grad.split_at_mut(b);
                let d_in = linear_back(
                    &lt.x_in,
                    d,
                    (t, h, h),
                    &p[w..w + h * h],
                    &mut g_lo[w..],
                    &mut g_hi[..h],
                );
                axpy(&mut dxin, 1.0, &d_in);
            }
            dx = dxin;
        }
        // embeddings
        let (g_lo, g_hi) = grad.split_at_mut(lay.eln_b);
        let de = layer_norm_back(
            &dx,
            &tr.xhat0,
            &tr.rstd0,
            &p[lay.eln_g..lay.eln_g + h],
            &mut g_lo[lay.eln_g..],
            &mut g_hi[..h],
        );
        for (r, &id) in tr.ids.iter().enumerate() {
            let row = &de[r * h..(r + 1) * h];
            let w = lay.word + (id as usize).min(c.vocab - 1) * h;
            axpy(&mut grad[w..w + h], 1.0, row);
            axpy(&mut grad[lay.pos + r * h..lay.pos + (r + 1) * h], 1.0, row);
            axpy(&mut grad[lay.typ..lay.typ + h], 1.0, row);
        }
        loss
    }

    /// Fine-tunes on (model input ids, labels per id) sequences, each at
    /// most [`max_len`](Self::max_len) long. `log` gets progress lines.
    pub fn train(
        &mut self,
        samples: &[(Vec<u32>, Vec<u8>)],
        cfg: BertTrainConfig,
        log: impl FnMut(&str),
    ) {
        self.train_with_checkpoints(samples, cfg, log, |_, _| {});
    }

    /// [`train`](Self::train), calling `checkpoint(step, model)` every
    /// `cfg.checkpoint_every` steps and at the end. The batch order depends
    /// only on the seed, so a run resumed with `cfg.start_step` continues
    /// where the checkpoint was taken (the optimizer moments start afresh).
    pub fn train_with_checkpoints(
        &mut self,
        samples: &[(Vec<u32>, Vec<u8>)],
        cfg: BertTrainConfig,
        mut log: impl FnMut(&str),
        mut checkpoint: impl FnMut(usize, &Self),
    ) {
        let n_params = self.params.len();
        let lay = Lay::new(self.cfg);
        let threads = cfg.threads.max(1);
        let mut m = vec![0.0f32; n_params];
        let mut v = vec![0.0f32; n_params];
        // one gradient buffer per thread, kept across steps
        let mut grads: Vec<Vec<f32>> = (0..threads).map(|_| vec![0.0f32; n_params]).collect();
        let mut rng = Rng(cfg.seed | 1);
        let mut order: Vec<usize> = (0..samples.len()).collect();
        let batch = cfg.batch.max(1);
        let steps_per_epoch = samples.len().div_ceil(batch).max(1);
        let total = (steps_per_epoch * cfg.epochs.max(1)) as f32;
        let warm = (total * cfg.warmup).max(1.0);
        // no weight decay on biases, layer norms and the position / type rows
        let h = self.cfg.hidden;
        let mut no_decay: Vec<(usize, usize)> = vec![(lay.pos, lay.eln_b + h)];
        for o in &lay.layers {
            for (at, n) in [
                (o.q_b, h),
                (o.k_b, h),
                (o.v_b, h),
                (o.o_b, h),
                (o.ln1_g, 2 * h),
                (o.i_b, self.cfg.inter),
                (o.f_b, h),
                (o.ln2_g, 2 * h),
            ] {
                no_decay.push((at, at + n));
            }
        }
        no_decay.push((lay.head_b, n_params));
        let mut decay = vec![true; n_params];
        for &(s, e) in &no_decay {
            decay[s..e].fill(false);
        }
        let start = std::time::Instant::now();
        let mut step = 0usize;
        let chunk = n_params.div_ceil(threads);
        for epoch in 0..cfg.epochs {
            for i in (1..order.len()).rev() {
                order.swap(i, (rng.next() as usize) % (i + 1));
            }
            let (mut ep_loss, mut ep_n) = (0.0f64, 0usize);
            for batch_ids in order.chunks(batch) {
                if step < cfg.start_step {
                    step += 1;
                    continue;
                }
                let me = &*self;
                // forward / backward; threads take the next sequence as they finish
                let next = std::sync::atomic::AtomicUsize::new(0);
                let next = &next;
                let stats: Vec<(f32, usize)> = thread::scope(|sc| {
                    let hs: Vec<_> = grads
                        .iter_mut()
                        .map(|g| {
                            sc.spawn(move || {
                                g.fill(0.0);
                                let (mut loss, mut n) = (0.0f32, 0usize);
                                while let Some(&s) = batch_ids
                                    .get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
                                {
                                    let (ids, labels) = &samples[s];
                                    let tr = me.forward(ids, true);
                                    loss += me.backward(&tr, labels, cfg.pos_weight, g);
                                    n += labels.iter().filter(|&&l| l != IGNORE).count();
                                }
                                (loss, n)
                            })
                        })
                        .collect();
                    hs.into_iter().filter_map(|h| h.join().ok()).collect()
                });
                let loss: f32 = stats.iter().map(|s| s.0).sum();
                let n: usize = stats.iter().map(|s| s.1).sum();
                if n == 0 {
                    continue;
                }
                let scale = 1.0 / n as f32;
                // sum the threads' gradients into the first buffer, in parallel slices
                let (first, rest) = grads.split_at_mut(1);
                let norm2: f32 = thread::scope(|sc| {
                    let rest = &*rest;
                    let hs: Vec<_> = first[0]
                        .chunks_mut(chunk)
                        .enumerate()
                        .map(|(k, g0)| {
                            sc.spawn(move || {
                                let off = k * chunk;
                                let mut s2 = 0.0f32;
                                for other in rest {
                                    axpy(g0, 1.0, &other[off..off + g0.len()]);
                                }
                                for x in g0.iter_mut() {
                                    *x *= scale;
                                    s2 += *x * *x;
                                }
                                s2
                            })
                        })
                        .collect();
                    hs.into_iter().filter_map(|h| h.join().ok()).sum()
                });
                let clip = (1.0 / norm2.sqrt().max(1e-12)).min(1.0);
                step += 1;
                let st = step as f32;
                let f = if st < warm {
                    st / warm
                } else {
                    ((total - st) / (total - warm).max(1.0)).max(0.0)
                };
                let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
                // bias correction counts the steps of this run (fresh moments)
                let local = (step - cfg.start_step) as i32;
                let (c1, c2) = (1.0 - b1.powi(local), 1.0 - b2.powi(local));
                let (lr_body, lr_head, wd) = (
                    f * cfg.learning_rate,
                    f * cfg.head_learning_rate,
                    cfg.weight_decay,
                );
                let head_w = lay.head_w;
                let g0 = &grads[0];
                let decay = &decay;
                thread::scope(|sc| {
                    for (k, ((pc, mc), vc)) in self
                        .params
                        .chunks_mut(chunk)
                        .zip(m.chunks_mut(chunk))
                        .zip(v.chunks_mut(chunk))
                        .enumerate()
                    {
                        sc.spawn(move || {
                            let off = k * chunk;
                            for (j, ((pv, mi), vi)) in pc
                                .iter_mut()
                                .zip(mc.iter_mut())
                                .zip(vc.iter_mut())
                                .enumerate()
                            {
                                let i = off + j;
                                let g = g0[i] * clip;
                                let lr = if i >= head_w { lr_head } else { lr_body };
                                *mi = b1 * *mi + (1.0 - b1) * g;
                                *vi = b2 * *vi + (1.0 - b2) * g * g;
                                if decay[i] {
                                    *pv -= lr * wd * *pv;
                                }
                                *pv -= lr * (*mi / c1) / ((*vi / c2).sqrt() + eps);
                            }
                        });
                    }
                });
                ep_loss += f64::from(loss);
                ep_n += n;
                if cfg.checkpoint_every > 0 && step.is_multiple_of(cfg.checkpoint_every) {
                    checkpoint(step, self);
                }
                if step.is_multiple_of(50) {
                    log(&format!(
                        "epoch {}/{} step {step}/{total}: loss {:.4} ({:.0}s)",
                        epoch + 1,
                        cfg.epochs,
                        ep_loss / ep_n.max(1) as f64,
                        start.elapsed().as_secs_f64()
                    ));
                }
            }
            log(&format!(
                "epoch {}/{} done: loss {:.4} over {ep_n} labels ({:.0}s)",
                epoch + 1,
                cfg.epochs,
                ep_loss / ep_n.max(1) as f64,
                start.elapsed().as_secs_f64()
            ));
        }
        checkpoint(step, self);
    }

    /// Model bytes: magic, shape, eps, vocabulary, then f32 parameters.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = self.header(MAGIC);
        for p in &self.params {
            out.extend_from_slice(&p.to_le_bytes());
        }
        out
    }

    /// [`to_bytes`](Self::to_bytes) with 8-bit weights (about a quarter of
    /// the size): each block of 32 parameters keeps its largest magnitude as
    /// the scale. Loading turns them back into f32.
    #[must_use]
    pub fn to_bytes_q8(&self) -> Vec<u8> {
        let mut out = self.header(MAGIC_Q8);
        for block in self.params.chunks(Q8_BLOCK) {
            let max = block.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let scale = max / 127.0;
            out.extend_from_slice(&scale.to_le_bytes());
            for &v in block {
                let q = if scale > 0.0 {
                    (v / scale).round().clamp(-127.0, 127.0) as i8
                } else {
                    0
                };
                out.push(q.to_le_bytes()[0]);
            }
        }
        out
    }

    fn header(&self, magic: &[u8; 8]) -> Vec<u8> {
        let c = self.cfg;
        let mut out = magic.to_vec();
        for v in [
            c.vocab, c.hidden, c.layers, c.heads, c.inter, c.max_pos, c.labels,
        ] {
            out.extend_from_slice(&u32::try_from(v).unwrap_or(0).to_le_bytes());
        }
        out.extend_from_slice(&self.eps.to_le_bytes());
        let (pieces, scores, unk) = self.vocab.parts();
        out.extend_from_slice(&unk.to_le_bytes());
        for (p, s) in pieces.iter().zip(scores) {
            let b = p.as_bytes();
            out.extend_from_slice(&u16::try_from(b.len()).unwrap_or(0).to_le_bytes());
            out.extend_from_slice(b);
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    /// True when `bytes` starts like a [`Bert`] model.
    #[must_use]
    pub fn is_model(bytes: &[u8]) -> bool {
        bytes.starts_with(MAGIC) || bytes.starts_with(MAGIC_Q8)
    }

    /// Parses [`to_bytes`](Self::to_bytes) output at the start of `bytes`;
    /// returns the model and the number of bytes used.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] for a truncated or foreign file.
    pub fn from_bytes(bytes: &[u8]) -> Result<(Self, usize)> {
        let bad = |m: &str| Error::InvalidInput(format!("bert model: {m}"));
        if !Self::is_model(bytes) {
            return Err(bad("bad magic"));
        }
        let mut at = 8usize;
        let u32_at = |at: &mut usize| -> Result<u32> {
            let v = bytes
                .get(*at..*at + 4)
                .and_then(|s| s.try_into().ok())
                .map(u32::from_le_bytes)
                .ok_or_else(|| bad("truncated"))?;
            *at += 4;
            Ok(v)
        };
        let mut dims = [0usize; 7];
        for d in &mut dims {
            *d = u32_at(&mut at)? as usize;
        }
        let cfg = BertConfig {
            vocab: dims[0],
            hidden: dims[1],
            layers: dims[2],
            heads: dims[3],
            inter: dims[4],
            max_pos: dims[5],
            labels: dims[6],
        };
        if !(1..=1 << 20).contains(&cfg.vocab)
            || !(1..=4096).contains(&cfg.hidden)
            || !(1..=64).contains(&cfg.layers)
            || cfg.heads == 0
            || !cfg.hidden.is_multiple_of(cfg.heads)
            || !(1..=16384).contains(&cfg.inter)
            || !(1..=8192).contains(&cfg.max_pos)
            || !(1..=1024).contains(&cfg.labels)
        {
            return Err(bad("bad shape"));
        }
        let eps = f32::from_bits(u32_at(&mut at)?);
        let unk = u32_at(&mut at)?;
        let mut pieces = Vec::with_capacity(cfg.vocab);
        let mut scores = Vec::with_capacity(cfg.vocab);
        for _ in 0..cfg.vocab {
            let n = bytes
                .get(at..at + 2)
                .map(|s| u16::from_le_bytes([s[0], s[1]]) as usize)
                .ok_or_else(|| bad("truncated"))?;
            at += 2;
            let p = bytes
                .get(at..at + n)
                .and_then(|s| std::str::from_utf8(s).ok())
                .ok_or_else(|| bad("bad piece"))?;
            pieces.push(p.to_string());
            at += n;
            scores.push(f32::from_bits(u32_at(&mut at)?));
        }
        let vocab = Unigram::new(pieces, scores, unk)?;
        let n = Lay::new(cfg).total;
        let (params, used) = if bytes.starts_with(MAGIC_Q8) {
            let len = n + n.div_ceil(Q8_BLOCK) * 4;
            let body = bytes.get(at..at + len).ok_or_else(|| bad("truncated"))?;
            let mut params = Vec::with_capacity(n);
            let mut rest = body;
            while params.len() < n {
                let k = Q8_BLOCK.min(n - params.len());
                let (head, tail) = rest.split_at(4 + k);
                let scale = f32::from_le_bytes([head[0], head[1], head[2], head[3]]);
                params.extend(
                    head[4..]
                        .iter()
                        .map(|&q| f32::from(i8::from_le_bytes([q])) * scale),
                );
                rest = tail;
            }
            (params, at + len)
        } else {
            let body = bytes.get(at..at + n * 4).ok_or_else(|| bad("truncated"))?;
            let params: Vec<f32> = body
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            (params, at + n * 4)
        };
        if params.iter().any(|p| !p.is_finite()) {
            return Err(bad("non-finite weight"));
        }
        Ok((Self::assemble(cfg, eps, params, vocab), used))
    }
}

/// Id of a control piece looked up by scanning (control pieces are not
/// in the matching index).
fn find(v: &Unigram, piece: &str) -> Option<u32> {
    (0..v.len() as u32).find(|&i| v.piece(i) == Some(piece))
}

/// A safetensors file in memory.
pub(crate) struct SafeTensors {
    bytes: Vec<u8>,
    header: Json,
    data: usize,
}

impl SafeTensors {
    pub(crate) fn read(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).map_err(Error::Io)?;
        let bad = || Error::InvalidInput("safetensors: bad header".into());
        let n = bytes
            .get(..8)
            .and_then(|s| s.try_into().ok())
            .map(u64::from_le_bytes)
            .ok_or_else(bad)? as usize;
        let text = bytes
            .get(8..8 + n)
            .and_then(|s| std::str::from_utf8(s).ok())
            .ok_or_else(bad)?;
        let header = Json::parse(text)?;
        Ok(Self {
            bytes,
            header,
            data: 8 + n,
        })
    }

    /// A tensor as f32 values with its shape, `None` if absent.
    pub(crate) fn tensor(&self, name: &str) -> Result<Option<(Vec<f32>, Vec<usize>)>> {
        let Some(e) = self.header.get(name) else {
            return Ok(None);
        };
        let bad = |m: &str| Error::InvalidInput(format!("safetensors {name}: {m}"));
        let dtype = e
            .get("dtype")
            .and_then(Json::as_str)
            .ok_or_else(|| bad("dtype"))?;
        let shape: Vec<usize> = e
            .get("shape")
            .and_then(Json::as_array)
            .ok_or_else(|| bad("shape"))?
            .iter()
            .map(|d| d.as_usize().ok_or_else(|| bad("shape")))
            .collect::<Result<_>>()?;
        let off = e
            .get("data_offsets")
            .and_then(Json::as_array)
            .ok_or_else(|| bad("offsets"))?;
        let (s, t) = match off {
            [a, b] => (
                a.as_usize().ok_or_else(|| bad("offsets"))?,
                b.as_usize().ok_or_else(|| bad("offsets"))?,
            ),
            _ => return Err(bad("offsets")),
        };
        let raw = self
            .bytes
            .get(self.data + s..self.data + t)
            .ok_or_else(|| bad("out of range"))?;
        let vals: Vec<f32> = match dtype {
            "F32" => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect(),
            "F16" => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f16_to_f32(u16::from_le_bytes(c)))
                .collect(),
            "BF16" => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f32::from_bits(u32::from(u16::from_le_bytes(c)) << 16))
                .collect(),
            _ => return Err(bad("unsupported dtype")),
        };
        if vals.len() != shape.iter().product::<usize>() {
            return Err(bad("size does not match shape"));
        }
        Ok(Some((vals, shape)))
    }
}

/// IEEE half to single precision.
fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1F);
    let man = u32::from(h & 0x3FF);
    let bits = match (exp, man) {
        (0, 0) => sign,
        (0, m) => {
            // subnormal
            let mut e = 127 - 15 + 1;
            let mut m = m;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3FF) << 13)
        }
        (0x1F, m) => sign | 0x7F80_0000 | (m << 13),
        (e, m) => sign | ((e + 127 - 15) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny(labels: usize) -> Bert {
        let pieces: Vec<String> = ["<s>", "<pad>", "</s>", "<unk>", "\u{2581}", "a", "b", "c"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let scores = vec![0.0, 0.0, 0.0, 0.0, -1.0, -2.0, -2.0, -2.0];
        let v = Unigram::new(pieces, scores, 3).expect("vocab");
        let cfg = BertConfig {
            vocab: 8,
            hidden: 8,
            layers: 2,
            heads: 2,
            inter: 16,
            max_pos: 16,
            labels,
        };
        let mut m = Bert::random(cfg, v, 5);
        // larger weights make the check sensitive
        for p in &mut m.params {
            *p *= 10.0;
        }
        let lay = Lay::new(cfg);
        for l in &lay.layers {
            for j in 0..8 {
                m.params[l.ln1_g + j] = 1.0 + 0.1 * j as f32;
                m.params[l.ln2_g + j] = 1.0 - 0.05 * j as f32;
            }
        }
        m
    }

    #[test]
    fn erf_is_accurate() {
        for (x, want) in [
            (0.0f32, 0.0f32),
            (0.5, 0.520_499_9),
            (1.0, 0.842_700_8),
            (-2.0, -0.995_322_3),
        ] {
            assert!((erf(x) - want).abs() < 1e-6, "{x}");
        }
    }

    #[test]
    fn gradient_matches_finite_differences() {
        for labels in [1usize, 3] {
            let mut m = tiny(labels);
            let ids = vec![0, 5, 6, 7, 5, 2];
            let lab: Vec<u8> = if labels == 1 {
                vec![IGNORE, 1, 0, 1, 0, IGNORE]
            } else {
                vec![IGNORE, 2, 0, 1, 1, IGNORE]
            };
            let mut grad = vec![0.0f32; m.params.len()];
            let tr = m.forward(&ids, true);
            m.backward(&tr, &lab, 1.5, &mut grad);
            let lay = Lay::new(m.cfg);
            let l0 = lay.layers[0];
            let l1 = lay.layers[1];
            let probe = [
                lay.word + 5 * 8 + 1,
                lay.pos + 2 * 8 + 3,
                lay.typ + 4,
                lay.eln_g + 2,
                l0.q_w + 9,
                l0.k_w + 17,
                l0.v_w + 30,
                l0.o_w + 3,
                l0.ln1_g + 1,
                l0.i_w + 40,
                l0.f_w + 77,
                l1.q_b + 2,
                l1.ln2_b + 5,
                lay.head_w + 3,
                lay.head_b,
            ];
            for &i in &probe {
                let orig = m.params[i];
                let h = 1e-2;
                let mut g = vec![0.0f32; grad.len()];
                m.params[i] = orig + h;
                let lp = m.backward(&m.forward(&ids, true), &lab, 1.5, &mut g);
                m.params[i] = orig - h;
                let lm = m.backward(&m.forward(&ids, true), &lab, 1.5, &mut g);
                m.params[i] = orig;
                let num = (lp - lm) / (2.0 * h);
                assert!(
                    (num - grad[i]).abs() < 2e-2 + 0.05 * num.abs(),
                    "labels {labels} param {i}: numeric {num} vs analytic {}",
                    grad[i]
                );
            }
        }
    }

    #[test]
    fn learns_and_roundtrips() {
        let mut m = tiny(1);
        for p in &mut m.params {
            *p *= 0.1;
        }
        // label: token "b"
        let samples: Vec<(Vec<u32>, Vec<u8>)> =
            [vec![5, 6, 7], vec![6, 5, 5], vec![7, 7, 6], vec![5, 7, 6]]
                .into_iter()
                .map(|ids| {
                    let lab: Vec<u8> = std::iter::once(IGNORE)
                        .chain(ids.iter().map(|&i| u8::from(i == 6)))
                        .chain(std::iter::once(IGNORE))
                        .collect();
                    (m.wrap(&ids), lab)
                })
                .collect();
        let tc = BertTrainConfig {
            epochs: 150,
            batch: 4,
            learning_rate: 3e-3,
            head_learning_rate: 3e-2,
            threads: 2,
            warmup: 0.0,
            ..BertTrainConfig::default()
        };
        m.train(&samples, tc, |_| {});
        let lg = m.logits(&m.wrap(&[6, 5, 7, 6]));
        assert!(
            lg[1] > 0.0 && lg[2] < 0.0 && lg[3] < 0.0 && lg[4] > 0.0,
            "{lg:?}"
        );
        let bytes = m.to_bytes();
        let (back, used) = Bert::from_bytes(&bytes).expect("roundtrip");
        assert_eq!(used, bytes.len());
        assert_eq!(back.logits(&back.wrap(&[6, 5])), m.logits(&m.wrap(&[6, 5])));
        assert!(Bert::from_bytes(&bytes[..bytes.len() - 1]).is_err());

        // 8-bit weights: about a quarter of the size, the same decisions
        let q = m.to_bytes_q8();
        let (qm, used) = Bert::from_bytes(&q).expect("q8 roundtrip");
        assert_eq!(used, q.len());
        assert!(q.len() * 3 < bytes.len());
        let (a, b) = (qm.logits(&qm.wrap(&[6, 5, 7, 6])), lg);
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 0.05 * y.abs().max(1.0), "{a:?} {b:?}");
        }
        assert!(Bert::from_bytes(&q[..q.len() - 1]).is_err());
    }

    #[test]
    fn half_floats() {
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24));
    }
}
