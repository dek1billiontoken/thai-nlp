//! Thai word segmentation with a fine-tuned transformer ([`Bert`]) and a
//! character head, ported from the joint trainer in `bench/joint/`
//! (`train_joint.py`, `JointModel.chars` and `Parser.parse`).
//!
//! Every subword piece's final hidden state goes to its characters. Each
//! character's input is `LayerNorm(proj(piece state) + char embedding +
//! position-in-piece embedding)`. A one-layer bidirectional LSTM reads the
//! characters, and a linear head gives one boundary logit per segmentation
//! convention (`tud`, `vistec`, `ws`, `khm`). A convention mix averages
//! their sigmoids. A character starts a word when that probability reaches
//! the threshold, or when it follows a space or starts the text. Spaces
//! never belong to a word.
//!
//! Texts longer than [`MAX_CHARS`] characters are cut near a space into
//! pieces that are segmented separately, as in the reference.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::bert::{Bert, SafeTensors};
use crate::error::{Error, Result};
use crate::json::Json;
use crate::ner_bert::parallel_map;

const MAGIC: &[u8; 8] = b"TNLPSEG1";
/// Characters per piece before a text is cut.
pub const MAX_CHARS: usize = 700;
/// Model input tokens, `<s>` and `</s>` included.
const MAX_LEN: usize = 512;
/// Character ids: code points below `0x1000`, others hashed into 1,024 slots.
const N_CHARS: usize = 0x1000 + 1024;
/// Position-in-piece ids (`0..=7`).
const N_POS: usize = 8;

/// Segmentation conventions of the boundary head, in column order.
pub const CONVENTIONS: [&str; 4] = ["tud", "vistec", "ws", "khm"];

/// True for the characters Python's `str.isspace` accepts.
fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Characters the reference treats as invisible after the last piece
/// (white space, format and control characters).
fn is_invisible(c: char) -> bool {
    is_space(c)
        || c.is_control()
        || matches!(
            c,
            '\u{00AD}'
                | '\u{0600}'..='\u{0605}'
                | '\u{061C}'
                | '\u{06DD}'
                | '\u{070F}'
                | '\u{180E}'
                | '\u{200B}'..='\u{200F}'
                | '\u{202A}'..='\u{202E}'
                | '\u{2060}'..='\u{2064}'
                | '\u{2066}'..='\u{206F}'
                | '\u{FEFF}'
                | '\u{FFF9}'..='\u{FFFB}'
        )
}

fn char_id(c: char) -> usize {
    let o = c as usize;
    if o < 0x1000 {
        o
    } else {
        0x1000 + o % 1024
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Weights of each convention in a mix: a name (`tud`, `vistec`, `ws`,
/// `khm`), an alias (`short` = tud 0.6 + ws 0.4, `long` = vistec,
/// `minimal` = khm, `all`) or `name:weight,...`, normalised to sum 1.
///
/// # Errors
/// [`Error::InvalidInput`] for an unknown name or a zero total weight.
pub fn parse_convention(spec: &str) -> Result<[f32; 4]> {
    let alias = |name: &str| -> Option<[f32; 4]> {
        match name {
            "short" => Some([0.6, 0.0, 0.4, 0.0]),
            "long" => Some([0.0, 1.0, 0.0, 0.0]),
            "minimal" => Some([0.0, 0.0, 0.0, 1.0]),
            "all" => Some([1.0; 4]),
            _ => CONVENTIONS.iter().position(|&c| c == name).map(|i| {
                let mut w = [0.0; 4];
                w[i] = 1.0;
                w
            }),
        }
    };
    let mut w = [0.0f32; 4];
    for part in spec.split(',') {
        let (name, weight) = part.split_once(':').unwrap_or((part, ""));
        let name = name.trim();
        let k: f32 = if weight.trim().is_empty() {
            1.0
        } else {
            weight
                .trim()
                .parse()
                .map_err(|_| Error::InvalidInput(format!("convention weight {weight:?}")))?
        };
        let a = alias(name).ok_or_else(|| {
            Error::InvalidInput(format!(
                "unknown convention {name:?}: use tud, vistec, ws, khm, short, long, minimal, all or name:weight,..."
            ))
        })?;
        for (x, y) in w.iter_mut().zip(a) {
            *x += k * y;
        }
    }
    let s: f32 = w.iter().sum();
    if s <= 0.0 {
        return Err(Error::InvalidInput("convention weights sum to zero".into()));
    }
    Ok(w.map(|x| x / s))
}

/// The character head: projection, embeddings, LayerNorm, BiLSTM, boundary logits.
#[derive(Debug, Clone)]
struct Head {
    hidden: usize,
    dim: usize,
    lstm: usize,
    eps: f32,
    proj_w: Vec<f32>,
    proj_b: Vec<f32>,
    cemb: Vec<f32>,
    pemb: Vec<f32>,
    ln_g: Vec<f32>,
    ln_b: Vec<f32>,
    /// per direction: input weights (4·lstm × dim), recurrent weights
    /// (4·lstm × lstm), summed biases (4·lstm); gates i, f, g, o
    w_ih: [Vec<f32>; 2],
    w_hh: [Vec<f32>; 2],
    bias: [Vec<f32>; 2],
    bound_w: Vec<f32>,
    bound_b: Vec<f32>,
}

impl Head {
    fn tensors(&self) -> [(&str, &Vec<f32>); 14] {
        [
            ("proj_w", &self.proj_w),
            ("proj_b", &self.proj_b),
            ("cemb", &self.cemb),
            ("pemb", &self.pemb),
            ("ln_g", &self.ln_g),
            ("ln_b", &self.ln_b),
            ("w_ih_f", &self.w_ih[0]),
            ("w_hh_f", &self.w_hh[0]),
            ("bias_f", &self.bias[0]),
            ("w_ih_b", &self.w_ih[1]),
            ("w_hh_b", &self.w_hh[1]),
            ("bias_b", &self.bias[1]),
            ("bound_w", &self.bound_w),
            ("bound_b", &self.bound_b),
        ]
    }

    /// Expected length of each tensor, in [`tensors`](Self::tensors) order.
    fn sizes(hidden: usize, dim: usize, lstm: usize) -> [usize; 14] {
        let g = 4 * lstm;
        let nc = CONVENTIONS.len();
        [
            dim * hidden,
            dim,
            N_CHARS * dim,
            N_POS * dim,
            dim,
            dim,
            g * dim,
            g * lstm,
            g,
            g * dim,
            g * lstm,
            g,
            nc * 2 * lstm,
            nc,
        ]
    }

    fn check(&self) -> Result<()> {
        let want = Self::sizes(self.hidden, self.dim, self.lstm);
        for ((name, t), n) in self.tensors().iter().zip(want) {
            if t.len() != n {
                return Err(Error::InvalidInput(format!(
                    "segmentation head: {name} has {} values, expected {n}",
                    t.len()
                )));
            }
        }
        Ok(())
    }

    /// Boundary logits (`n × 4`) for characters with piece states
    /// `pstate[c]` (already projected, `dim` each), char ids and positions.
    fn logits(&self, pstate: &[&[f32]], cids: &[usize], pos: &[usize]) -> Vec<f32> {
        let (d, lh, n) = (self.dim, self.lstm, cids.len());
        let mut x = vec![0.0f32; n * d];
        for c in 0..n {
            let row = &mut x[c * d..(c + 1) * d];
            let ce = &self.cemb[cids[c] * d..(cids[c] + 1) * d];
            let pe = &self.pemb[pos[c] * d..(pos[c] + 1) * d];
            for k in 0..d {
                row[k] = pstate[c][k] + ce[k] + pe[k];
            }
            let mean = row.iter().sum::<f32>() / d as f32;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
            let r = 1.0 / (var + self.eps).sqrt();
            for k in 0..d {
                row[k] = (row[k] - mean) * r * self.ln_g[k] + self.ln_b[k];
            }
        }
        // BiLSTM: forward states in [0, lh), backward in [lh, 2·lh)
        let mut hs = vec![0.0f32; n * 2 * lh];
        let g = 4 * lh;
        let mut gates = vec![0.0f32; g];
        for dir in 0..2 {
            let (wi, wh, b) = (&self.w_ih[dir], &self.w_hh[dir], &self.bias[dir]);
            let mut h = vec![0.0f32; lh];
            let mut cell = vec![0.0f32; lh];
            for step in 0..n {
                let t = if dir == 0 { step } else { n - 1 - step };
                let xt = &x[t * d..(t + 1) * d];
                for (j, gv) in gates.iter_mut().enumerate() {
                    let mut s = b[j];
                    let wr = &wi[j * d..(j + 1) * d];
                    for k in 0..d {
                        s += wr[k] * xt[k];
                    }
                    let hr = &wh[j * lh..(j + 1) * lh];
                    for k in 0..lh {
                        s += hr[k] * h[k];
                    }
                    *gv = s;
                }
                for k in 0..lh {
                    let i = sigmoid(gates[k]);
                    let f = sigmoid(gates[lh + k]);
                    let gg = gates[2 * lh + k].tanh();
                    let o = sigmoid(gates[3 * lh + k]);
                    cell[k] = f * cell[k] + i * gg;
                    h[k] = o * cell[k].tanh();
                }
                hs[t * 2 * lh + dir * lh..t * 2 * lh + (dir + 1) * lh].copy_from_slice(&h);
            }
        }
        let nc = CONVENTIONS.len();
        let mut out = vec![0.0f32; n * nc];
        for c in 0..n {
            let hc = &hs[c * 2 * lh..(c + 1) * 2 * lh];
            for j in 0..nc {
                let w = &self.bound_w[j * 2 * lh..(j + 1) * 2 * lh];
                out[c * nc + j] =
                    self.bound_b[j] + w.iter().zip(hc).map(|(a, b)| a * b).sum::<f32>();
            }
        }
        out
    }

    /// `proj(state)` for every row of `states` (`rows × hidden`).
    fn project(&self, states: &[f32]) -> Vec<f32> {
        let (h, d) = (self.hidden, self.dim);
        let rows = states.len() / h;
        let mut out = vec![0.0f32; rows * d];
        for r in 0..rows {
            let s = &states[r * h..(r + 1) * h];
            for j in 0..d {
                let w = &self.proj_w[j * h..(j + 1) * h];
                out[r * d + j] = self.proj_b[j] + w.iter().zip(s).map(|(a, b)| a * b).sum::<f32>();
            }
        }
        out
    }
}

/// Transformer word segmenter. See the module documentation.
#[derive(Debug, Clone)]
pub struct SegBert {
    bert: Bert,
    head: Head,
}

impl SegBert {
    /// Imports a directory written by `bench/joint/export_seg.py`: the
    /// encoder (`config.json`, `tokenizer.json`, `model.safetensors`) and
    /// `seg_head.safetensors`.
    ///
    /// # Errors
    /// I/O errors or a checkpoint that does not fit.
    pub fn from_dir<P: AsRef<Path>>(dir: P) -> Result<Self> {
        let dir = dir.as_ref();
        let bert = Bert::from_hf_dir(dir, 1, None, 1)?;
        let st = SafeTensors::read(&dir.join("seg_head.safetensors"))?;
        let get = |name: &str| -> Result<(Vec<f32>, Vec<usize>)> {
            st.tensor(name)?.ok_or_else(|| {
                Error::InvalidInput(format!("segmentation head: missing tensor {name}"))
            })
        };
        let (proj_w, ps) = get("proj.weight")?;
        let (w_ih_f, ls) = get("clstm.weight_ih_l0")?;
        let (dim, hidden) = (ps[0], ps[1]);
        let lstm = ls[0] / 4;
        let sum =
            |a: Vec<f32>, b: Vec<f32>| a.iter().zip(&b).map(|(x, y)| x + y).collect::<Vec<f32>>();
        let eps = fs::read_to_string(dir.join("seg_head.json"))
            .ok()
            .and_then(|t| Json::parse(&t).ok())
            .and_then(|j| j.get("ln_eps").and_then(Json::as_f64))
            .unwrap_or(1e-5) as f32;
        let head = Head {
            hidden,
            dim,
            lstm,
            eps,
            proj_w,
            proj_b: get("proj.bias")?.0,
            cemb: get("cemb.weight")?.0,
            pemb: get("pemb.weight")?.0,
            ln_g: get("ln.weight")?.0,
            ln_b: get("ln.bias")?.0,
            w_ih: [w_ih_f, get("clstm.weight_ih_l0_reverse")?.0],
            w_hh: [
                get("clstm.weight_hh_l0")?.0,
                get("clstm.weight_hh_l0_reverse")?.0,
            ],
            bias: [
                sum(get("clstm.bias_ih_l0")?.0, get("clstm.bias_hh_l0")?.0),
                sum(
                    get("clstm.bias_ih_l0_reverse")?.0,
                    get("clstm.bias_hh_l0_reverse")?.0,
                ),
            ],
            bound_w: get("bound.weight")?.0,
            bound_b: get("bound.bias")?.0,
        };
        head.check()?;
        if hidden != bert.config().hidden {
            return Err(Error::InvalidInput(format!(
                "segmentation head reads width {hidden}, the encoder has {}",
                bert.config().hidden
            )));
        }
        Ok(Self { bert, head })
    }

    /// The transformer.
    #[must_use]
    pub fn bert(&self) -> &Bert {
        &self.bert
    }

    /// Each character's boundary probability for convention weights `conv`
    /// (see [`parse_convention`]), for a text of at most [`MAX_CHARS`]
    /// characters. The result has one value per character that the model
    /// reads. That is every character, unless the token limit cuts the text.
    #[must_use]
    pub fn boundary_probs(&self, text: &str, conv: &[f32; 4]) -> Vec<f32> {
        let chars: Vec<char> = text.chars().collect();
        let toks = self.bert.tokenize(text);
        let w = MAX_LEN.min(self.bert.max_len()) - 2;
        let mut toks = &toks[..toks.len().min(w)];
        // a trailing space leaves a lone `▁` that the reference tokenizer does not emit
        while toks.last().is_some_and(|t| t.span.is_empty()) {
            toks = &toks[..toks.len() - 1];
        }
        if chars.is_empty() {
            return Vec::new();
        }
        let mut char_at = vec![0usize; text.len() + 1];
        for (k, (b, c)) in text.char_indices().enumerate() {
            char_at[b..b + c.len_utf8()].fill(k);
        }
        char_at[text.len()] = chars.len();
        // piece of each character (index in the model input: `<s>` is 0) and position in it
        let n = chars.len();
        let mut c2p = vec![0usize; n];
        let mut pos = vec![0usize; n];
        let mut cov = vec![false; n];
        let mut last_end = 0usize;
        for (k, t) in toks.iter().enumerate() {
            let (mut a, mut b) = (char_at[t.span.start], char_at[t.span.end]);
            // the reference tokenizer gives a lone `▁` the first character of its word
            if a == b && b < n {
                b += 1;
            }
            while a < b && is_space(chars[a]) {
                a += 1;
            }
            while b > a && is_space(chars[b - 1]) {
                b -= 1;
            }
            for c in a..b {
                c2p[c] = k + 1;
                pos[c] = (c - a).min(N_POS - 1);
                cov[c] = true;
            }
            if b > a {
                last_end = last_end.max(b);
            }
        }
        let len = if chars[last_end..].iter().all(|&c| is_invisible(c)) {
            n
        } else {
            last_end
        };
        let mut prev = 1usize;
        for c in 0..len {
            if cov[c] {
                prev = c2p[c];
            } else {
                c2p[c] = prev;
                pos[c] = 0;
            }
        }
        let ids: Vec<u32> = toks.iter().map(|t| t.id).collect();
        let states = self.bert.hidden_states(&self.bert.wrap(&ids));
        let proj = self.head.project(&states);
        let d = self.head.dim;
        let rows = proj.len() / d;
        let pstate: Vec<&[f32]> = (0..len)
            .map(|c| {
                let r = c2p[c].min(rows.saturating_sub(1));
                &proj[r * d..(r + 1) * d]
            })
            .collect();
        let cids: Vec<usize> = chars[..len].iter().map(|&c| char_id(c)).collect();
        let logits = self.head.logits(&pstate, &cids, &pos[..len]);
        let nc = CONVENTIONS.len();
        (0..len)
            .map(|c| {
                (0..nc)
                    .filter(|&j| conv[j] > 0.0)
                    .map(|j| conv[j] * sigmoid(logits[c * nc + j]))
                    .sum()
            })
            .collect()
    }

    /// Word spans (`start..end` in characters) of `text`.
    #[must_use]
    pub fn segment(&self, text: &str, conv: &[f32; 4], threshold: f32) -> Vec<(usize, usize)> {
        let chars: Vec<char> = text.chars().collect();
        let mut out = Vec::new();
        for (off, piece) in split_long(&chars, MAX_CHARS) {
            let s: String = piece.iter().collect();
            let probs = self.boundary_probs(&s, conv);
            out.extend(
                word_spans(piece, &probs, threshold)
                    .into_iter()
                    .map(|(a, b)| (a + off, b + off)),
            );
        }
        out
    }

    /// Words of `text`.
    #[must_use]
    pub fn words(&self, text: &str, conv: &[f32; 4], threshold: f32) -> Vec<String> {
        let chars: Vec<char> = text.chars().collect();
        self.segment(text, conv, threshold)
            .into_iter()
            .map(|(a, b)| chars[a..b].iter().collect())
            .collect()
    }

    /// [`segment`](Self::segment) for many texts on all cores.
    #[must_use]
    pub fn segment_batch<S: AsRef<str> + Sync>(
        &self,
        texts: &[S],
        conv: &[f32; 4],
        threshold: f32,
    ) -> Vec<Vec<(usize, usize)>> {
        parallel_map(texts, |t| self.segment(t.as_ref(), conv, threshold))
    }

    /// Model bytes: magic, head shape and weights (f32), then the transformer.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = self.prefix();
        out.extend_from_slice(&self.bert.to_bytes());
        out
    }

    /// [`to_bytes`](Self::to_bytes) with an 8-bit transformer (the head stays f32).
    #[must_use]
    pub fn to_bytes_q8(&self) -> Vec<u8> {
        let mut out = self.prefix();
        out.extend_from_slice(&self.bert.to_bytes_q8());
        out
    }

    fn prefix(&self) -> Vec<u8> {
        let h = &self.head;
        let mut out = MAGIC.to_vec();
        for v in [h.hidden, h.dim, h.lstm] {
            out.extend_from_slice(&u32::try_from(v).unwrap_or(0).to_le_bytes());
        }
        out.extend_from_slice(&h.eps.to_le_bytes());
        for (_, t) in h.tensors() {
            for v in t {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    /// True when `bytes` starts like a [`SegBert`] model.
    #[must_use]
    pub fn is_model(bytes: &[u8]) -> bool {
        bytes.starts_with(MAGIC)
    }

    /// Parses [`to_bytes`](Self::to_bytes) / [`to_bytes_q8`](Self::to_bytes_q8) output.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] for a truncated or foreign file.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let bad = |m: &str| Error::InvalidInput(format!("segmentation transformer: {m}"));
        if !Self::is_model(bytes) {
            return Err(bad("bad magic"));
        }
        let mut at = MAGIC.len();
        let mut word = || -> Result<[u8; 4]> {
            let w = bytes
                .get(at..at + 4)
                .and_then(|s| s.try_into().ok())
                .ok_or_else(|| bad("truncated"))?;
            at += 4;
            Ok(w)
        };
        let hidden = u32::from_le_bytes(word()?) as usize;
        let dim = u32::from_le_bytes(word()?) as usize;
        let lstm = u32::from_le_bytes(word()?) as usize;
        let eps = f32::from_le_bytes(word()?);
        if hidden == 0
            || dim == 0
            || lstm == 0
            || hidden > 1 << 16
            || dim > 1 << 16
            || lstm > 1 << 16
        {
            return Err(bad("bad head shape"));
        }
        let mut read = |n: usize| -> Result<Vec<f32>> {
            let end = at
                .checked_add(n.checked_mul(4).ok_or_else(|| bad("bad head shape"))?)
                .ok_or_else(|| bad("bad head shape"))?;
            let raw = bytes.get(at..end).ok_or_else(|| bad("truncated"))?;
            at = end;
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect())
        };
        let s = Head::sizes(hidden, dim, lstm);
        let mut t: Vec<Vec<f32>> = Vec::with_capacity(s.len());
        for n in s {
            t.push(read(n)?);
        }
        let mut t = t.into_iter();
        let mut next = || t.next().unwrap_or_default();
        let head = Head {
            hidden,
            dim,
            lstm,
            eps,
            proj_w: next(),
            proj_b: next(),
            cemb: next(),
            pemb: next(),
            ln_g: next(),
            ln_b: next(),
            w_ih: [next(), Vec::new()],
            w_hh: [next(), Vec::new()],
            bias: [next(), Vec::new()],
            bound_w: Vec::new(),
            bound_b: Vec::new(),
        };
        let head = Head {
            w_ih: [head.w_ih[0].clone(), next()],
            w_hh: [head.w_hh[0].clone(), next()],
            bias: [head.bias[0].clone(), next()],
            bound_w: next(),
            bound_b: next(),
            ..head
        };
        head.check()?;
        let (bert, _) = Bert::from_bytes(bytes.get(at..).ok_or_else(|| bad("truncated"))?)?;
        if bert.config().hidden != hidden {
            return Err(bad("head and encoder widths differ"));
        }
        Ok(Self { bert, head })
    }
}

/// Pieces of at most `n` characters, cut after a space in the second half
/// of the window when there is one: `(offset, piece)`.
fn split_long(chars: &[char], n: usize) -> Vec<(usize, &[char])> {
    if chars.len() <= n {
        return vec![(0, chars)];
    }
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < chars.len() {
        if chars.len() - pos <= n {
            out.push((pos, &chars[pos..]));
            break;
        }
        let cut = (pos + n / 2..pos + n)
            .rev()
            .find(|&i| chars[i] == ' ')
            .map_or(pos + n, |i| i + 1);
        out.push((pos, &chars[pos..cut]));
        pos = cut;
    }
    out
}

/// Word spans of one piece from its boundary probabilities (one per
/// character the model read; later characters are not segmented, as in
/// the reference).
fn word_spans(chars: &[char], probs: &[f32], threshold: f32) -> Vec<(usize, usize)> {
    let len = probs.len().min(chars.len());
    let starts: Vec<usize> = (0..len)
        .filter(|&c| {
            !is_space(chars[c]) && (probs[c] >= threshold || c == 0 || is_space(chars[c - 1]))
        })
        .collect();
    let mut out = Vec::with_capacity(starts.len());
    for (q, &a) in starts.iter().enumerate() {
        let mut e = starts.get(q + 1).copied().unwrap_or(len);
        while e > a + 1 && is_space(chars[e - 1]) {
            e -= 1;
        }
        let mut z = a;
        while z < e && !is_space(chars[z]) {
            z += 1;
        }
        out.push((a, z));
    }
    out
}

/// Several [`SegBert`] models whose boundary probabilities are averaged.
#[derive(Debug, Clone)]
pub struct SegEnsemble {
    models: Vec<SegBert>,
}

impl SegEnsemble {
    /// # Errors
    /// [`Error::InvalidInput`] without models.
    pub fn new(models: Vec<SegBert>) -> Result<Self> {
        if models.is_empty() {
            return Err(Error::InvalidInput("no segmentation model".into()));
        }
        Ok(Self { models })
    }

    /// Word spans of `text`, from the mean of the models' probabilities.
    #[must_use]
    pub fn segment(&self, text: &str, conv: &[f32; 4], threshold: f32) -> Vec<(usize, usize)> {
        if let [one] = self.models.as_slice() {
            return one.segment(text, conv, threshold);
        }
        let chars: Vec<char> = text.chars().collect();
        let mut out = Vec::new();
        for (off, piece) in split_long(&chars, MAX_CHARS) {
            let s: String = piece.iter().collect();
            let all: Vec<Vec<f32>> = self
                .models
                .iter()
                .map(|m| m.boundary_probs(&s, conv))
                .collect();
            let len = all.iter().map(Vec::len).min().unwrap_or(0);
            let k = all.len() as f32;
            let mean: Vec<f32> = (0..len)
                .map(|c| all.iter().map(|p| p[c]).sum::<f32>() / k)
                .collect();
            out.extend(
                word_spans(piece, &mean, threshold)
                    .into_iter()
                    .map(|(a, b)| (a + off, b + off)),
            );
        }
        out
    }

    /// [`segment`](Self::segment) for many texts on all cores.
    #[must_use]
    pub fn segment_batch<S: AsRef<str> + Sync>(
        &self,
        texts: &[S],
        conv: &[f32; 4],
        threshold: f32,
    ) -> Vec<Vec<(usize, usize)>> {
        parallel_map(texts, |t| self.segment(t.as_ref(), conv, threshold))
    }
}

/// Convention weights by name, for reports (`{"tud": 0.6, "ws": 0.4}`).
#[must_use]
pub fn convention_map(w: &[f32; 4]) -> BTreeMap<&'static str, f32> {
    CONVENTIONS
        .iter()
        .zip(w)
        .filter(|(_, &v)| v > 0.0)
        .map(|(&k, &v)| (k, v))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conventions_parse_like_the_reference() {
        let s = parse_convention("short").unwrap();
        assert!((s[0] - 0.6).abs() < 1e-6 && (s[2] - 0.4).abs() < 1e-6);
        let m = parse_convention("tud:0.8,ws:0.2").unwrap();
        assert!((m[0] - 0.8).abs() < 1e-6 && (m[2] - 0.2).abs() < 1e-6);
        let a = parse_convention("all").unwrap();
        assert!(a.iter().all(|&x| (x - 0.25).abs() < 1e-6));
        assert!(parse_convention("nope").is_err());
        assert_eq!(convention_map(&s).len(), 2);
    }

    #[test]
    fn long_texts_are_cut_after_a_space_in_the_second_half() {
        let text: Vec<char> = "ab cd ef gh".chars().collect();
        let parts = split_long(&text, 6);
        let joined: String = parts.iter().flat_map(|(_, p)| p.iter()).collect();
        assert_eq!(joined, "ab cd ef gh");
        assert_eq!(parts[0], (0, &text[..6]));
        assert!(parts.iter().all(|(_, p)| p.len() <= 6));
    }

    #[test]
    fn spaces_start_words_and_never_belong_to_them() {
        let chars: Vec<char> = "กา  มา ดี".chars().collect();
        let probs = vec![0.0; chars.len()];
        let spans = word_spans(&chars, &probs, 0.5);
        let words: Vec<String> = spans
            .iter()
            .map(|&(a, b)| chars[a..b].iter().collect())
            .collect();
        assert_eq!(words, ["กา", "มา", "ดี"]);
        let mut p = probs.clone();
        p[1] = 0.9;
        let words: Vec<String> = word_spans(&chars, &p, 0.5)
            .iter()
            .map(|&(a, b)| chars[a..b].iter().collect())
            .collect();
        assert_eq!(words, ["ก", "า", "มา", "ดี"]);
    }

    #[test]
    fn lstm_matches_a_hand_computed_step() {
        // one character, dim 1, lstm 1: gates i, f, g, o = 0.5·x
        let head = Head {
            hidden: 1,
            dim: 1,
            lstm: 1,
            eps: 1e-5,
            proj_w: vec![1.0],
            proj_b: vec![0.0],
            cemb: vec![0.0; N_CHARS],
            pemb: vec![0.0; N_POS],
            ln_g: vec![1.0],
            ln_b: vec![2.0],
            w_ih: [vec![0.5; 4], vec![0.5; 4]],
            w_hh: [vec![0.0; 4], vec![0.0; 4]],
            bias: [vec![0.0; 4], vec![0.0; 4]],
            bound_w: vec![1.0; 8],
            bound_b: vec![0.0; 4],
        };
        head.check().unwrap();
        // LayerNorm of a single value is ln_b = 2, so every gate input is 1
        let pstate = [vec![0.3f32]];
        let refs: Vec<&[f32]> = pstate.iter().map(Vec::as_slice).collect();
        let l = head.logits(&refs, &[65], &[0]);
        let c = sigmoid(1.0) * 1.0f32.tanh();
        let h = sigmoid(1.0) * c.tanh();
        assert!((l[0] - 2.0 * h).abs() < 1e-6);
    }
}
