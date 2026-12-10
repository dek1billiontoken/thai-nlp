//! Learned Thai word segmenter: a character-level Averaged Perceptron that
//! decides, at every Thai character-cluster boundary, whether a word starts
//! there.
//!
//! Features: character n-grams around the boundary, Thai character classes,
//! dictionary evidence (longest dictionary word starting / ending at the
//! boundary) and the dictionary `newmm` segmentation itself, so the model
//! learns where the dictionary is right and where a corpus disagrees with it.
//!
//! Hard rules, never learned: no boundary inside a Thai character cluster, or
//! inside a Latin/digit run that `newmm` keeps whole. Everything else —
//! including punctuation, spaces and numbers, where corpora disagree — is
//! learned, with `newmm`'s decision as a feature.

use std::fs;
use std::path::Path;

use crate::error::{Error, Result};
use crate::normalizer::normalize;
use crate::tcc::tcc_iter;
use crate::tokenizer::Tokenizer;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;
const MAGIC: &[u8; 8] = b"TNLPSEG1";
/// Optional model section listing the segmentation styles.
const STYLE_TAG: &[u8; 4] = b"STY1";
/// Most styles one model can hold.
pub const MAX_STYLES: usize = 16;

/// Default number of hashed feature buckets (2^20).
pub const DEFAULT_SEG_BUCKETS: usize = 1 << 20;

#[inline]
fn fnv(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

#[inline]
const fn is_thai(c: char) -> bool {
    matches!(c, '\u{0E01}'..='\u{0E5B}')
}

/// Coarse character class used as a feature.
fn class(c: char) -> u8 {
    match c {
        'ก'..='ฮ' => b'c',                                         // consonant
        'เ'..='ไ' => b'l',                                         // leading vowel
        'ะ' | 'า' | 'ำ' | 'ๅ' => b'f',                             // following vowel
        '\u{0E31}' | '\u{0E34}'..='\u{0E3A}' | '\u{0E47}' => b'u', // above/below vowel
        '\u{0E48}'..='\u{0E4B}' => b't',                           // tone mark
        '\u{0E4C}'..='\u{0E4E}' => b'k',                           // thanthakhat etc.
        'ๆ' | 'ฯ' => b'r',
        '๐'..='๙' | '0'..='9' => b'd',
        c if c.is_whitespace() => b's',
        c if c.is_alphabetic() => b'a',
        _ => b'p',
    }
}

/// Per-text precomputed context shared by training and inference.
pub(crate) struct Ctx {
    pub(crate) chars: Vec<char>,
    /// byte offset of each char, plus text.len() at the end
    pub(crate) offsets: Vec<usize>,
    /// TCC boundary before char i
    pub(crate) tcc: Vec<bool>,
    /// newmm boundary before char i
    pub(crate) newmm: Vec<bool>,
    /// longest dictionary word (chars) starting at i, ending at i
    pub(crate) dict_start: Vec<u8>,
    pub(crate) dict_end: Vec<u8>,
    /// the text's bytes
    pub(crate) bytes: Vec<u8>,
    /// byte end of the longest dictionary word starting at char i (0 = none)
    pub(crate) dict_start_end: Vec<usize>,
}

impl Ctx {
    pub(crate) fn new(text: &str, tok: &Tokenizer) -> Self {
        let chars: Vec<char> = text.chars().collect();
        let n = chars.len();
        let mut offsets: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
        offsets.push(text.len());
        let byte_to_char = |b: usize| offsets.binary_search(&b).ok();

        let mut tcc = vec![false; n + 1];
        let mut off = 0usize;
        if let Some(t) = tcc.first_mut() {
            *t = true;
        }
        for cl in tcc_iter(text) {
            off += cl.len();
            if let Some(ci) = byte_to_char(off) {
                if let Some(t) = tcc.get_mut(ci) {
                    *t = true;
                }
            }
        }

        let mut newmm = vec![false; n + 1];
        let mut off = 0usize;
        for t in tok.tokenize_normalized(text, true) {
            if let Some(ci) = byte_to_char(off) {
                if let Some(b) = newmm.get_mut(ci) {
                    *b = true;
                }
            }
            off += t.len();
        }

        let mut dict_start_end = vec![0usize; n + 1];
        let mut dict_start = vec![0u8; n + 1];
        let mut dict_end = vec![0u8; n + 1];
        for i in 0..n {
            if !chars.get(i).copied().is_some_and(is_thai) {
                continue;
            }
            let Some(rest) = offsets.get(i).and_then(|&b| text.get(b..)) else {
                continue;
            };
            for (blen, word) in tok.dict().prefix_matches(rest) {
                let wl = word.chars().count();
                let Some(&start_b) = offsets.get(i) else {
                    continue;
                };
                // Only words that end on a TCC boundary count.
                let Some(e) = byte_to_char(start_b + blen) else {
                    continue;
                };
                if !tcc.get(e).copied().unwrap_or(false) {
                    continue;
                }
                let wl8 = u8::try_from(wl.min(255)).unwrap_or(255);
                if let Some(s) = dict_start.get_mut(i) {
                    if wl8 > *s {
                        *s = wl8;
                        if let Some(e) = dict_start_end.get_mut(i) {
                            *e = start_b + blen;
                        }
                    }
                }
                if let Some(s) = dict_end.get_mut(e) {
                    *s = (*s).max(wl8);
                }
            }
        }
        Self {
            chars,
            offsets,
            tcc,
            newmm,
            dict_start,
            dict_end,
            bytes: text.as_bytes().to_vec(),
            dict_start_end,
        }
    }

    fn text_bytes(&self, a: usize, b: usize) -> &[u8] {
        self.bytes.get(a..b).unwrap_or(&[])
    }

    fn longest_word_at(&self, i: usize) -> Option<&[u8]> {
        let end = *self.dict_start_end.get(i)?;
        let start = *self.offsets.get(i)?;
        (end > start).then(|| self.text_bytes(start, end))
    }

    fn ch(&self, i: isize) -> char {
        if i < 0 {
            return '\u{2}';
        }
        self.chars.get(i as usize).copied().unwrap_or('\u{3}')
    }

    /// Decision kind at boundary before char i (0 < i < n):
    /// Some(true/false) when fixed by a hard rule, None when the model decides.
    fn fixed(&self, i: usize) -> Option<bool> {
        let (Some(&a), Some(&b)) = (self.chars.get(i - 1), self.chars.get(i)) else {
            return Some(true);
        };
        // Never split inside a Thai character cluster; everything else
        // (including non-Thai text, where `newmm` is a feature) is learned.
        if is_thai(a) && is_thai(b) && !self.tcc.get(i).copied().unwrap_or(false) {
            return Some(false);
        }
        // Never split inside a non-Thai alphanumeric run that newmm keeps
        // whole and that is not adjacent to punctuation (URLs, words, numbers
        // are decided by the model only at punctuation and spaces).
        if !is_thai(a)
            && !is_thai(b)
            && a.is_alphanumeric()
            && b.is_alphanumeric()
            && !self.newmm.get(i).copied().unwrap_or(false)
        {
            return Some(false);
        }
        None
    }
}

fn bucket_len(n: u8) -> u8 {
    match n {
        0 => 0,
        1..=2 => 1,
        3..=4 => 2,
        5..=7 => 3,
        _ => 4,
    }
}

/// Learned word segmenter. See the module documentation.
#[derive(Debug, Clone)]
pub struct Segmenter {
    weights: Vec<f32>,
    mask: usize,
    tokenizer: Tokenizer,
    /// Segmentation styles (corpus conventions) the model was trained on;
    /// empty for a single-style model.
    styles: Vec<String>,
    /// Style used by `segment` (index into `styles`).
    style: usize,
}

impl Default for Segmenter {
    fn default() -> Self {
        Self::new()
    }
}

impl Segmenter {
    /// Untrained segmenter on the built-in dictionary.
    #[must_use]
    pub fn new() -> Self {
        Self::with_tokenizer(Tokenizer::new(), DEFAULT_SEG_BUCKETS)
    }

    /// Untrained segmenter using `tokenizer` (its dictionary and `newmm`
    /// output become features) with `buckets` hashed weights (rounded up to
    /// a power of two). Use the same tokenizer at training and inference.
    #[must_use]
    pub fn with_tokenizer(tokenizer: Tokenizer, buckets: usize) -> Self {
        let size = buckets.max(1 << 10).next_power_of_two();
        Self {
            weights: vec![0.0; size],
            mask: size - 1,
            tokenizer,
            styles: Vec::new(),
            style: 0,
        }
    }

    /// Style names, in training order; empty for a single-style model.
    #[must_use]
    pub fn styles(&self) -> &[String] {
        &self.styles
    }

    /// Name of the style `segment` follows, if the model has styles.
    #[must_use]
    pub fn style(&self) -> Option<&str> {
        self.styles.get(self.style).map(String::as_str)
    }

    /// Selects the style `segment` follows.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] when the model has no style of that name.
    pub fn set_style(&mut self, name: &str) -> Result<()> {
        match self.styles.iter().position(|s| s == name) {
            Some(i) => {
                self.style = i;
                Ok(())
            }
            None => Err(Error::InvalidInput(format!(
                "segmenter has no style {name:?} (styles: {})",
                if self.styles.is_empty() {
                    "none".to_string()
                } else {
                    self.styles.join(", ")
                }
            ))),
        }
    }

    fn features(
        &self,
        ctx: &Ctx,
        i: usize,
        since: usize,
        style: Option<usize>,
        out: &mut Vec<usize>,
    ) {
        out.clear();
        let ii = i as isize;
        let mut push = |parts: &[&[u8]]| {
            let mut h = FNV_OFFSET;
            for p in parts {
                h = fnv(h, p);
                h = fnv(h, &[0xff]);
            }
            out.push((h as usize) & self.mask);
        };
        let mut buf = [[0u8; 4]; 8];
        // chars at offsets -3..=+3 relative to i (boundary sits before i)
        let mut cs: [&[u8]; 7] = [&[]; 7];
        for (k, slot) in buf.iter_mut().take(7).enumerate() {
            let c = ctx.ch(ii - 3 + k as isize);
            let n = c.encode_utf8(slot).len();
            cs[k] = &slot[..n];
        }
        let cl: Vec<u8> = (0..7).map(|k| class(ctx.ch(ii - 3 + k as isize))).collect();
        push(&[b"bias"]);
        for (k, c) in cs.iter().enumerate() {
            push(&[b"u", &[k as u8], c]);
        }
        // bigrams and trigrams around the boundary (index 3 is char i)
        for k in 1..6 {
            push(&[b"b", &[k as u8], cs[k], cs[k + 1]]);
        }
        for k in 1..5 {
            push(&[b"t", &[k as u8], cs[k], cs[k + 1], cs[k + 2]]);
        }
        push(&[b"q", cs[1], cs[2], cs[3], cs[4]]);
        push(&[b"q2", cs[2], cs[3], cs[4], cs[5]]);
        push(&[b"cl", &cl[1..6]]);
        push(&[b"cl3", &cl[2..5]]);
        let nm = u8::from(ctx.newmm.get(i).copied().unwrap_or(false));
        let ds = bucket_len(ctx.dict_start.get(i).copied().unwrap_or(0));
        let de = bucket_len(ctx.dict_end.get(i).copied().unwrap_or(0));
        push(&[b"nm", &[nm]]);
        push(&[b"nmc", &[nm], cs[2], cs[3]]);
        push(&[b"nmcl", &[nm], &cl[2..5]]);
        push(&[b"ds", &[ds]]);
        push(&[b"de", &[de]]);
        push(&[b"dsde", &[ds, de, nm]]);
        push(&[b"dsc", &[ds], cs[3]]);
        push(&[b"dec", &[de], cs[2]]);
        let s = u8::try_from(since.min(8)).unwrap_or(8);
        push(&[b"since", &[s]]);
        push(&[b"sincec", &[s], cs[3]]);
        push(&[b"sincenm", &[s, nm]]);
        // Longer character context.
        push(&[b"f5a", cs[0], cs[1], cs[2], cs[3], cs[4]]);
        push(&[b"f5b", cs[1], cs[2], cs[3], cs[4], cs[5]]);
        push(&[b"f5c", cs[2], cs[3], cs[4], cs[5], cs[6]]);
        push(&[b"cl7", &cl]);
        // The word built so far (since the last boundary, up to 10 chars),
        // alone and with the next character: a learned lexicon.
        let from = i.saturating_sub(since.min(10));
        if let (Some(&a), Some(&b)) = (ctx.offsets.get(from), ctx.offsets.get(i)) {
            let pw = ctx.text_bytes(a, b);
            push(&[b"pw", pw]);
            push(&[b"pwn", pw, cs[3]]);
            push(&[b"pwnm", pw, &[nm]]);
        }
        // The longest dictionary word starting here, by identity.
        if let Some(w) = ctx.longest_word_at(i) {
            push(&[b"dw", w]);
        }
        // Style-specific copy of every feature (feature augmentation): the
        // shared copy learns what the corpora agree on, the style copy where
        // that corpus's word convention differs.
        if let Some(st) = style {
            let base = out.len();
            for k in 0..base {
                let Some(&f) = out.get(k) else { continue };
                let h = fnv(
                    fnv(FNV_OFFSET, &[b's', st as u8]),
                    &(f as u64).to_le_bytes(),
                );
                out.push((h as usize) & self.mask);
            }
        }
    }

    fn score(&self, feats: &[usize]) -> f32 {
        feats.iter().filter_map(|&b| self.weights.get(b)).sum()
    }

    /// Walks the boundaries of `ctx` left to right; `decide` gets the
    /// features and model score of each model-decided boundary and returns the
    /// decision to keep. Returns boundary flags (before char i).
    fn walk(
        &self,
        ctx: &Ctx,
        style: Option<usize>,
        mut decide: impl FnMut(usize, &[usize], f32) -> bool,
    ) -> Vec<bool> {
        let n = ctx.chars.len();
        let mut bounds = vec![false; n + 1];
        if let Some(b) = bounds.first_mut() {
            *b = true;
        }
        if let Some(b) = bounds.get_mut(n) {
            *b = true;
        }
        let mut feats = Vec::with_capacity(96);
        let mut last = 0usize;
        for i in 1..n {
            let is_b = match ctx.fixed(i) {
                Some(b) => b,
                None => {
                    self.features(ctx, i, i - last, style, &mut feats);
                    let s = self.score(&feats);
                    decide(i, &feats, s)
                }
            };
            if is_b {
                last = i;
                if let Some(b) = bounds.get_mut(i) {
                    *b = true;
                }
            }
        }
        bounds
    }

    /// Trains on gold-segmented sentences (each a list of words whose
    /// concatenation is the sentence text; whitespace may be its own word).
    /// Deterministic: same corpus and epochs give the same model.
    pub fn train<S: AsRef<str>>(&mut self, corpus: &[Vec<S>], epochs: usize) {
        let tagged: Vec<(usize, &[S])> = corpus.iter().map(|w| (0, w.as_slice())).collect();
        self.styles.clear();
        self.style = 0;
        self.train_inner(&tagged, false, epochs);
    }

    /// Trains one model on several corpora that follow different word
    /// conventions (styles), e.g. `[("tud", tud), ("pud", pud)]`. Every
    /// feature gets a shared and a per-style weight, so each style is
    /// learned from all the data without the conventions fighting. The first
    /// style is the default for [`segment`](Self::segment); change it with
    /// [`set_style`](Self::set_style).
    ///
    /// # Errors
    /// [`Error::InvalidInput`] for no style, more than [`MAX_STYLES`], an
    /// empty or repeated name, or a name longer than 255 bytes.
    pub fn train_styles<S: AsRef<str>>(
        &mut self,
        corpora: &[(&str, &[Vec<S>])],
        epochs: usize,
    ) -> Result<()> {
        if corpora.is_empty() || corpora.len() > MAX_STYLES {
            return Err(Error::InvalidInput(format!(
                "need 1 to {MAX_STYLES} styles, got {}",
                corpora.len()
            )));
        }
        let mut names: Vec<String> = Vec::new();
        for (name, _) in corpora {
            if name.is_empty() || name.len() > 255 || names.iter().any(|n| n == name) {
                return Err(Error::InvalidInput(format!(
                    "bad or repeated style name {name:?}"
                )));
            }
            names.push((*name).to_string());
        }
        let tagged: Vec<(usize, &[S])> = corpora
            .iter()
            .enumerate()
            .flat_map(|(k, (_, c))| c.iter().map(move |w| (k, w.as_slice())))
            .collect();
        self.styles = names;
        self.style = 0;
        self.train_inner(&tagged, true, epochs);
        Ok(())
    }

    fn train_inner<S: AsRef<str>>(
        &mut self,
        corpus: &[(usize, &[S])],
        styled: bool,
        epochs: usize,
    ) {
        let ctxs: Vec<(Ctx, Vec<bool>, Option<usize>)> = corpus
            .iter()
            .filter_map(|&(style, words)| {
                let text: String = words.iter().map(AsRef::as_ref).collect();
                if text.is_empty() {
                    return None;
                }
                let ctx = Ctx::new(&text, &self.tokenizer);
                let mut gold = vec![false; ctx.chars.len() + 1];
                let mut ci = 0usize;
                for w in words {
                    if let Some(g) = gold.get_mut(ci) {
                        *g = true;
                    }
                    ci += w.as_ref().chars().count();
                }
                if let Some(g) = gold.get_mut(ci) {
                    *g = true;
                }
                Some((ctx, gold, styled.then_some(style)))
            })
            .collect();
        let size = self.weights.len();
        let mut totals = vec![0.0f32; size];
        let mut stamps = vec![0u32; size];
        let mut step: u32 = 0;
        let mut order: Vec<usize> = (0..ctxs.len()).collect();
        let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
        for epoch in 0..epochs {
            // First half: gold history (teacher forcing); second half: the
            // model's own history, as at inference.
            let own_history = epoch * 2 >= epochs;
            for i in (1..order.len()).rev() {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                order.swap(i, (rng as usize) % (i + 1));
            }
            for &k in &order {
                let Some((ctx, gold, style)) = ctxs.get(k) else {
                    continue;
                };
                // Collect updates, applied after the walk uses current weights.
                let mut updates: Vec<(Vec<usize>, f32)> = Vec::new();
                self.walk(ctx, *style, |i, feats, s| {
                    step = step.saturating_add(1);
                    let want = gold.get(i).copied().unwrap_or(false);
                    let got = s > 0.0;
                    if want != got {
                        updates.push((feats.to_vec(), if want { 1.0 } else { -1.0 }));
                    }
                    // Teacher forcing: history features follow gold (tried predicted
                    // history on BEST: no better).
                    if own_history {
                        got
                    } else {
                        want
                    }
                });
                for (feats, delta) in updates {
                    for b in feats {
                        if let (Some(w), Some(t), Some(st)) = (
                            self.weights.get_mut(b),
                            totals.get_mut(b),
                            stamps.get_mut(b),
                        ) {
                            *t += step.saturating_sub(*st) as f32 * *w;
                            *st = step;
                            *w += delta;
                        }
                    }
                }
            }
        }
        // Average.
        let denom = step.max(1) as f32;
        for ((w, t), st) in self.weights.iter_mut().zip(&totals).zip(&stamps) {
            let total = t + step.saturating_sub(*st) as f32 * *w;
            *w = total / denom;
        }
    }

    /// Segments already-normalized text, zero-copy.
    #[must_use]
    pub fn segment_normalized<'a>(&self, text: &'a str, keep_whitespace: bool) -> Vec<&'a str> {
        if text.is_empty() {
            return Vec::new();
        }
        let ctx = Ctx::new(text, &self.tokenizer);
        let style = (!self.styles.is_empty()).then_some(self.style);
        let bounds = self.walk(&ctx, style, |_, _, s| s > 0.0);
        let mut out = Vec::new();
        let mut start = 0usize;
        for (i, &b) in bounds.iter().enumerate().skip(1) {
            if b {
                let (Some(&sb), Some(&eb)) = (ctx.offsets.get(start), ctx.offsets.get(i)) else {
                    continue;
                };
                if let Some(tok) = text.get(sb..eb) {
                    if keep_whitespace || !tok.chars().all(char::is_whitespace) {
                        out.push(tok);
                    }
                }
                start = i;
            }
        }
        out
    }

    /// Normalizes and segments `text`.
    #[must_use]
    pub fn segment(&self, text: &str, keep_whitespace: bool) -> Vec<String> {
        let norm = normalize(text);
        self.segment_normalized(&norm, keep_whitespace)
            .into_iter()
            .map(str::to_owned)
            .collect()
    }

    /// Number of non-zero weights.
    #[must_use]
    pub fn feature_count(&self) -> usize {
        self.weights.iter().filter(|w| **w != 0.0).count()
    }

    /// Sparse binary model: magic, bucket count, then (index, weight) pairs.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let nz: Vec<(u32, f32)> = self
            .weights
            .iter()
            .enumerate()
            .filter(|(_, w)| **w != 0.0)
            .filter_map(|(i, w)| u32::try_from(i).ok().map(|i| (i, *w)))
            .collect();
        let mut out = Vec::with_capacity(16 + nz.len() * 8);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&u32::try_from(self.weights.len()).unwrap_or(0).to_le_bytes());
        out.extend_from_slice(&u32::try_from(nz.len()).unwrap_or(0).to_le_bytes());
        for (i, w) in nz {
            out.extend_from_slice(&i.to_le_bytes());
            out.extend_from_slice(&w.to_le_bytes());
        }
        if !self.styles.is_empty() {
            out.extend_from_slice(STYLE_TAG);
            out.push(u8::try_from(self.styles.len()).unwrap_or(0));
            for name in &self.styles {
                out.push(u8::try_from(name.len()).unwrap_or(0));
                out.extend_from_slice(name.as_bytes());
            }
        }
        out
    }

    /// Loads a model written by [`to_bytes`](Self::to_bytes), on `tokenizer`.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] for a truncated or foreign file.
    pub fn from_bytes_with(bytes: &[u8], tokenizer: Tokenizer) -> Result<Self> {
        let bad = |m: &str| Error::InvalidInput(format!("segmenter model: {m}"));
        if bytes.get(..8) != Some(MAGIC.as_slice()) {
            return Err(bad("bad magic"));
        }
        let u32_at = |o: usize| -> Result<u32> {
            bytes
                .get(o..o + 4)
                .and_then(|s| s.try_into().ok())
                .map(u32::from_le_bytes)
                .ok_or_else(|| bad("truncated"))
        };
        let size = u32_at(8)? as usize;
        if !size.is_power_of_two() || size > (1 << 26) {
            return Err(bad("bad bucket count"));
        }
        let count = u32_at(12)? as usize;
        let end = count
            .checked_mul(8)
            .and_then(|b| b.checked_add(16))
            .filter(|&e| e <= bytes.len())
            .ok_or_else(|| bad("length mismatch"))?;
        let styles = match bytes.get(end..) {
            Some([]) | None => Vec::new(),
            Some(rest) => parse_styles(rest).ok_or_else(|| bad("bad style section"))?,
        };
        let mut weights = vec![0.0f32; size];
        for k in 0..count {
            let o = 16 + k * 8;
            let i = u32_at(o)? as usize;
            let w = f32::from_bits(u32_at(o + 4)?);
            *weights
                .get_mut(i)
                .ok_or_else(|| bad("index out of range"))? = w;
        }
        Ok(Self {
            weights,
            mask: size - 1,
            tokenizer,
            styles,
            style: 0,
        })
    }

    /// [`from_bytes_with`](Self::from_bytes_with) on the built-in dictionary.
    ///
    /// # Errors
    /// See [`from_bytes_with`](Self::from_bytes_with).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Self::from_bytes_with(bytes, Tokenizer::new())
    }

    /// Writes the model to `path`.
    ///
    /// # Errors
    /// I/O errors.
    pub fn save_to_file<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        fs::write(path, self.to_bytes()).map_err(Error::Io)
    }

    /// Reads a model from `path` on the built-in dictionary.
    ///
    /// # Errors
    /// I/O errors or an invalid model.
    pub fn load_from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        Self::from_bytes(&fs::read(path).map_err(Error::Io)?)
    }
}

/// Style names from a model's `STY1` section; `None` when malformed.
fn parse_styles(bytes: &[u8]) -> Option<Vec<String>> {
    let rest = bytes.strip_prefix(STYLE_TAG.as_slice())?;
    let (&n, mut rest) = rest.split_first()?;
    if n == 0 || usize::from(n) > MAX_STYLES {
        return None;
    }
    let mut names = Vec::with_capacity(usize::from(n));
    for _ in 0..n {
        let (&len, tail) = rest.split_first()?;
        let name = std::str::from_utf8(tail.get(..usize::from(len))?).ok()?;
        if name.is_empty() || names.iter().any(|x: &String| x == name) {
            return None;
        }
        names.push(name.to_string());
        rest = tail.get(usize::from(len)..)?;
    }
    rest.is_empty().then_some(names)
}

/// Reads gold word segmentation from CoNLL-U: each sentence's FORMs, with a
/// `" "` word inserted after a FORM unless its MISC has `SpaceAfter=No`
/// (trailing space dropped).
///
/// # Errors
/// [`Error::InvalidInput`] for a row with fewer than 2 columns.
pub fn parse_conllu_words(text: &str) -> Result<Vec<Vec<String>>> {
    let mut out = Vec::new();
    let mut cur: Vec<String> = Vec::new();
    let mut finish = |cur: &mut Vec<String>| {
        if cur.last().is_some_and(|w| w == " ") {
            cur.pop();
        }
        if !cur.is_empty() {
            out.push(std::mem::take(cur));
        }
    };
    for (n, line) in text.lines().enumerate() {
        let line = line.trim_end_matches('\r');
        if line.trim().is_empty() {
            finish(&mut cur);
            continue;
        }
        if line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        let (Some(id), Some(form)) = (cols.first(), cols.get(1)) else {
            return Err(Error::InvalidInput(format!(
                "CoNLL-U line {}: too few columns",
                n + 1
            )));
        };
        if cols.len() < 2 {
            return Err(Error::InvalidInput(format!(
                "CoNLL-U line {}: too few columns",
                n + 1
            )));
        }
        if id.contains('-') || id.contains('.') {
            continue;
        }
        cur.push((*form).to_string());
        if !cols.get(9).is_some_and(|m| m.contains("SpaceAfter=No")) {
            cur.push(" ".to_string());
        }
    }
    finish(&mut cur);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use thai_nlp_dict::Trie;

    fn corpus() -> Vec<Vec<&'static str>> {
        vec![
            vec!["การ", "เปลี่ยน", "ไป", "ใช้", "ระบบ"],
            vec!["ฉัน", "กิน", "ข้าว", " ", "ที่", "บ้าน"],
            vec!["การ", "ขนส่ง", "จะ", "ช่วย", "ได้"],
            vec!["เขา", "ไป", "ตลาด", " ", "ซื้อ", "ข้าว"],
        ]
    }

    #[test]
    fn learns_training_corpus() {
        let tok = Tokenizer::with_dict(Trie::from_words([
            "การเปลี่ยน",
            "ไป",
            "ใช้",
            "ระบบ",
            "ฉัน",
            "กิน",
            "ข้าว",
        ]));
        let mut seg = Segmenter::with_tokenizer(tok, 1 << 14);
        let c = corpus();
        seg.train(&c, 20);
        for words in &c {
            let text: String = words.concat();
            let got = seg.segment_normalized(&text, true);
            assert_eq!(&got, words, "{text}");
        }
        assert!(seg.feature_count() > 0);
    }

    #[test]
    fn non_thai_spans_follow_newmm_and_roundtrip_bytes() {
        let mut seg = Segmenter::with_tokenizer(Tokenizer::new(), 1 << 14);
        seg.train(&corpus(), 5);
        let got = seg.segment_normalized("ราคา 1,250.50 บาท https://rust-lang.org", false);
        assert!(got.contains(&"1,250.50"));
        assert!(got.contains(&"https://rust-lang.org"));
        let bytes = seg.to_bytes();
        let back = Segmenter::from_bytes(&bytes).expect("roundtrip");
        assert_eq!(back.weights, seg.weights);
        assert!(Segmenter::from_bytes(b"nope").is_err());
        let mut cut = bytes.clone();
        cut.pop();
        assert!(Segmenter::from_bytes(&cut).is_err());
    }

    #[test]
    fn styles_follow_their_own_corpus_and_roundtrip() {
        let tok = Tokenizer::with_dict(Trie::from_words(["การ", "เปลี่ยน", "ไป", "ใช้"]));
        let joined = vec![vec!["การเปลี่ยน", "ไป", "ใช้"]; 3];
        let split = vec![vec!["การ", "เปลี่ยน", "ไป", "ใช้"]; 3];
        let mut seg = Segmenter::with_tokenizer(tok.clone(), 1 << 14);
        seg.train_styles(&[("a", joined.as_slice()), ("b", split.as_slice())], 10)
            .expect("styles");
        assert_eq!(seg.styles(), ["a", "b"]);
        assert_eq!(seg.segment_normalized("การเปลี่ยนไปใช้", false)[0], "การเปลี่ยน");
        seg.set_style("b").expect("b");
        assert_eq!(seg.segment_normalized("การเปลี่ยนไปใช้", false)[0], "การ");
        assert!(seg.set_style("c").is_err());
        let back = Segmenter::from_bytes_with(&seg.to_bytes(), tok).expect("roundtrip");
        assert_eq!(back.styles(), seg.styles());
        assert_eq!(back.style(), Some("a"));
        let mut cut = seg.to_bytes();
        cut.pop();
        assert!(Segmenter::from_bytes(&cut).is_err());
        assert!(seg
            .clone()
            .train_styles(&[("a", joined.as_slice()), ("a", split.as_slice())], 1)
            .is_err());
    }

    #[test]
    fn conllu_words_keep_spaces() {
        let c = "1\tก\t_\tX\t_\t_\t_\t_\t_\tSpaceAfter=No\n2\tข\t_\tX\t_\t_\t_\t_\t_\t_\n3\tค\t_\tX\t_\t_\t_\t_\t_\t_\n\n";
        let w = parse_conllu_words(c).expect("ok");
        assert_eq!(w, vec![vec!["ก", "ข", " ", "ค"]]);
    }
}
