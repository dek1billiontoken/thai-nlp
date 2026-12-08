//! Learned Thai sentence segmentation: an Averaged Perceptron that decides,
//! after every word, whether a sentence ends there.
//!
//! Thai marks most sentence ends with a space, but also puts spaces inside
//! sentences, and text from speech recognition or chat often has no spaces
//! at all. The model sees the words around each candidate end (from the
//! `newmm` tokenizer), whether a space follows, and how long the current
//! sentence is, so it can learn both the space-separated and the unspaced
//! case. Train it on documents written as their sentences
//! ([`SentenceSegmenter::train`]); [`parse_sentence_docs`] reads the text
//! format the CLI uses.

use std::fs;
use std::path::Path;

use crate::error::{Error, Result};
use crate::ner::ClusterTable;
use crate::tokenizer::Tokenizer;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;
const MAGIC: &[u8; 8] = b"TNLPSNT1";
const CLUSTER_TAG: &[u8; 4] = b"CLU1";
const THRESHOLD_TAG: &[u8; 4] = b"THR1";

/// Default number of hashed feature buckets (2^20).
pub const DEFAULT_SENT_BUCKETS: usize = 1 << 20;

#[inline]
fn fnv(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

fn class(c: char) -> u8 {
    match c {
        'ก'..='ฮ' => b'c',
        'เ'..='ไ' => b'l',
        'ะ' | 'า' | 'ำ' | 'ๅ' => b'f',
        '\u{0E31}' | '\u{0E34}'..='\u{0E3A}' | '\u{0E47}'..='\u{0E4E}' => b'u',
        'ๆ' | 'ฯ' => b'r',
        '๐'..='๙' | '0'..='9' => b'd',
        '.' | '!' | '?' | '？' | '！' | '。' => b'e',
        '"' | '\'' | '“' | '”' | '‘' | '’' | '(' | ')' | '[' | ']' => b'q',
        c if c.is_alphabetic() => b'a',
        _ => b'p',
    }
}

fn bucket(n: usize) -> u8 {
    match n {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 3,
        4..=5 => 4,
        6..=8 => 5,
        9..=12 => 6,
        13..=20 => 7,
        21..=35 => 8,
        _ => 9,
    }
}

/// One word of a text with what follows it.
struct Word<'a> {
    text: &'a str,
    /// byte offset just after the word
    end: usize,
    /// whitespace between this word and the next
    space_after: bool,
    chars: usize,
    /// open quotation marks / brackets after this word
    depth: u8,
}

fn words<'a>(text: &'a str, tok: &Tokenizer) -> Vec<Word<'a>> {
    let mut out: Vec<Word<'a>> = Vec::new();
    let mut off = 0usize;
    for t in tok.tokenize_normalized(text, true) {
        off += t.len();
        if t.chars().all(char::is_whitespace) {
            if let Some(w) = out.last_mut() {
                w.space_after = true;
            }
            continue;
        }
        out.push(Word {
            text: t,
            end: off,
            space_after: false,
            chars: t.chars().count(),
            depth: 0,
        });
    }
    // quote / bracket depth after each word (ASCII quotes toggle)
    let (mut curly, mut ascii, mut paren) = (0i32, false, 0i32);
    for w in &mut out {
        for c in w.text.chars() {
            match c {
                '“' | '‘' | '«' => curly += 1,
                '”' | '’' | '»' => curly = (curly - 1).max(0),
                '"' => ascii = !ascii,
                '(' | '[' => paren += 1,
                ')' | ']' => paren = (paren - 1).max(0),
                _ => {}
            }
        }
        let d = curly.min(2) + i32::from(ascii) + paren.min(1);
        w.depth = u8::try_from(d.clamp(0, 3)).unwrap_or(3);
    }
    out
}

/// Learned sentence segmenter. See the module documentation.
#[derive(Debug, Clone)]
pub struct SentenceSegmenter {
    weights: Vec<f32>,
    mask: usize,
    tokenizer: Tokenizer,
    clusters: ClusterTable,
    /// A sentence ends where the score is above this.
    threshold: f32,
}

impl Default for SentenceSegmenter {
    fn default() -> Self {
        Self::new()
    }
}

impl SentenceSegmenter {
    /// Untrained model on the built-in dictionary.
    #[must_use]
    pub fn new() -> Self {
        Self::with_tokenizer(Tokenizer::new(), DEFAULT_SENT_BUCKETS)
    }

    /// Untrained model whose words come from `tokenizer`, with `buckets`
    /// hashed weights (rounded up to a power of two).
    #[must_use]
    pub fn with_tokenizer(tokenizer: Tokenizer, buckets: usize) -> Self {
        let size = buckets.max(1 << 10).next_power_of_two();
        Self {
            weights: vec![0.0; size],
            mask: size - 1,
            tokenizer,
            clusters: ClusterTable::default(),
            threshold: 0.0,
        }
    }

    /// Adds word-cluster features (e.g. `thai-embed cluster` output; set
    /// before training, saved with the model).
    #[must_use]
    pub fn with_clusters(mut self, clusters: ClusterTable) -> Self {
        self.clusters = clusters;
        self
    }

    /// Score above which a sentence ends (default 0; lower splits more).
    #[must_use]
    pub fn threshold(&self) -> f32 {
        self.threshold
    }

    /// Sets the decision threshold (saved with the model).
    pub fn set_threshold(&mut self, t: f32) {
        self.threshold = t;
    }

    /// Features of a sentence end after word `k`; `since` words and
    /// `since_chars` characters since the last end.
    fn features(
        &self,
        ws: &[Word],
        k: usize,
        since: usize,
        since_chars: usize,
        out: &mut Vec<usize>,
    ) {
        out.clear();
        let mut push = |parts: &[&[u8]]| {
            let mut h = FNV_OFFSET;
            for p in parts {
                h = fnv(h, p);
                h = fnv(h, &[0xff]);
            }
            out.push((h as usize) & self.mask);
        };
        let w = |d: isize| -> &[u8] {
            usize::try_from(k as isize + d)
                .ok()
                .and_then(|i| ws.get(i))
                .map_or(b"\x02".as_slice(), |x| x.text.as_bytes())
        };
        let sp = |d: isize| -> u8 {
            usize::try_from(k as isize + d)
                .ok()
                .and_then(|i| ws.get(i))
                .map_or(2, |x| u8::from(x.space_after))
        };
        let (w_2, w_1, w0, w1, w2) = (w(-2), w(-1), w(0), w(1), w(2));
        let s0 = sp(0);
        let last = ws
            .get(k)
            .and_then(|x| x.text.chars().next_back())
            .unwrap_or(' ');
        let first = ws
            .get(k + 1)
            .and_then(|x| x.text.chars().next())
            .unwrap_or(' ');
        let (cl, cf) = (class(last), class(first));
        let mut lb = [0u8; 4];
        let mut fb = [0u8; 4];
        let lc = last.encode_utf8(&mut lb).as_bytes();
        let fc = first.encode_utf8(&mut fb).as_bytes();
        let sb = bucket(since);
        let scb = bucket(since_chars / 4);
        // words until the next space (how long the next unspaced run is)
        let mut run = 0usize;
        for x in ws.iter().skip(k + 1) {
            run += 1;
            if x.space_after || run > 30 {
                break;
            }
        }
        let rb = bucket(run);
        let len0 = bucket(ws.get(k).map_or(0, |x| x.chars));

        push(&[b"bias"]);
        push(&[b"s0", &[s0]]);
        push(&[b"s", &[sp(-1), s0, sp(1)]]);
        push(&[b"w0", w0]);
        push(&[b"w1", w1]);
        push(&[b"w-1", w_1]);
        push(&[b"w2", w2]);
        push(&[b"w-2", w_2]);
        push(&[b"w0s", w0, &[s0]]);
        push(&[b"w1s", w1, &[s0]]);
        push(&[b"w01", w0, w1]);
        push(&[b"w01s", w0, w1, &[s0]]);
        push(&[b"w-10", w_1, w0]);
        push(&[b"w-10s", w_1, w0, &[s0]]);
        push(&[b"w12", w1, w2]);
        push(&[b"w12s", w1, w2, &[s0]]);
        push(&[b"cc", &[cl, cf, s0]]);
        push(&[b"lc", lc, &[s0]]);
        push(&[b"fc", fc, &[s0]]);
        push(&[b"lfc", lc, fc, &[s0]]);
        push(&[b"since", &[sb, s0]]);
        push(&[b"sincec", &[scb, s0]]);
        push(&[b"since1", &[sb], w1]);
        push(&[b"since0", &[sb], w0]);
        push(&[b"run", &[rb, s0]]);
        push(&[b"runsince", &[rb, sb, s0]]);
        push(&[b"len0", &[len0, s0]]);
        // open quotes: a sentence rarely ends inside one
        let depth = ws.get(k).map_or(0, |x| x.depth);
        push(&[b"q", &[depth, s0]]);
        push(&[b"qc", &[depth, cl, cf, s0]]);
        // the space-delimited chunk before and after the candidate end
        let mut prev_chunk = 0usize;
        for i in (0..=k).rev() {
            if i < k && ws.get(i).is_some_and(|x| x.space_after) {
                break;
            }
            if prev_chunk >= 8 {
                break;
            }
            if let Some(x) = ws.get(i) {
                push(&[b"pb", x.text.as_bytes(), &[s0]]);
                prev_chunk += 1;
            }
        }
        let mut next_chunk = 0usize;
        let mut next_chars = 0usize;
        for x in ws.iter().skip(k + 1).take(8) {
            push(&[b"nb", x.text.as_bytes(), &[s0]]);
            next_chunk += 1;
            next_chars += x.chars;
            if x.space_after {
                break;
            }
        }
        push(&[b"chunks", &[bucket(prev_chunk), bucket(next_chunk), s0]]);
        push(&[b"nchars", &[bucket(next_chars / 3), s0]]);
        if !self.clusters.is_empty() {
            let cid = |d: isize| -> Option<&[u32]> {
                let i = usize::try_from(k as isize + d).ok()?;
                self.clusters.get(ws.get(i)?.text)
            };
            let (c_1, c0, c1, c2) = (cid(-1), cid(0), cid(1), cid(2));
            for col in 0..self.clusters.columns {
                let id = |c: Option<&[u32]>| -> [u8; 4] {
                    c.and_then(|v| v.get(col))
                        .map_or(u32::MAX, |&x| x)
                        .to_le_bytes()
                };
                let (a, b, c, d) = (id(c_1), id(c0), id(c1), id(c2));
                let cb = [col as u8];
                push(&[b"k0", &cb, &b, &[s0]]);
                push(&[b"k1", &cb, &c, &[s0]]);
                push(&[b"k01", &cb, &b, &c, &[s0]]);
                push(&[b"k-10", &cb, &a, &b, &[s0]]);
                push(&[b"k12", &cb, &c, &d, &[s0]]);
                push(&[b"kw0", &cb, &c, w0]);
                push(&[b"kw1", &cb, &b, w1]);
            }
        }
    }

    fn score(&self, feats: &[usize]) -> f32 {
        feats.iter().filter_map(|&b| self.weights.get(b)).sum()
    }

    /// Decisions after each word but the last, left to right.
    fn walk(&self, ws: &[Word], mut decide: impl FnMut(usize, &[usize], f32) -> bool) -> Vec<bool> {
        let n = ws.len();
        let mut ends = vec![false; n];
        let mut feats = Vec::with_capacity(32);
        let (mut since, mut since_chars) = (0usize, 0usize);
        for k in 0..n.saturating_sub(1) {
            since += 1;
            since_chars += ws.get(k).map_or(0, |x| x.chars);
            self.features(ws, k, since, since_chars, &mut feats);
            let s = self.score(&feats);
            if decide(k, &feats, s) {
                if let Some(e) = ends.get_mut(k) {
                    *e = true;
                }
                since = 0;
                since_chars = 0;
            }
        }
        ends
    }

    /// Trains on documents, each the list of its sentences as written
    /// (spaces kept; a document's text is their concatenation).
    /// Deterministic: same documents and epochs give the same model.
    pub fn train<S: AsRef<str>>(&mut self, docs: &[Vec<S>], epochs: usize) {
        let data: Vec<(String, Vec<usize>)> = docs
            .iter()
            .filter_map(|sents| {
                let text: String = sents.iter().map(AsRef::as_ref).collect();
                if text.trim().is_empty() {
                    return None;
                }
                // byte offset of the end of each sentence's last non-space char
                let mut ends = Vec::new();
                let mut off = 0usize;
                for s in sents {
                    let s = s.as_ref();
                    let trimmed = s.trim_end().len();
                    if s.trim().is_empty() {
                        off += s.len();
                        continue;
                    }
                    ends.push(off + trimmed);
                    off += s.len();
                }
                Some((text, ends))
            })
            .collect();
        let size = self.weights.len();
        let mut totals = vec![0.0f32; size];
        let mut stamps = vec![0u32; size];
        let mut step: u32 = 0;
        let mut order: Vec<usize> = (0..data.len()).collect();
        let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
        for epoch in 0..epochs {
            let own_history = epoch * 2 >= epochs;
            for i in (1..order.len()).rev() {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                order.swap(i, (rng as usize) % (i + 1));
            }
            for &d in &order {
                let Some((text, gold_ends)) = data.get(d) else {
                    continue;
                };
                let ws = words(text, &self.tokenizer);
                let gold: Vec<bool> = ws
                    .iter()
                    .map(|w| gold_ends.binary_search(&w.end).is_ok())
                    .collect();
                let mut updates: Vec<(Vec<usize>, f32)> = Vec::new();
                self.walk(&ws, |k, feats, s| {
                    step = step.saturating_add(1);
                    let want = gold.get(k).copied().unwrap_or(false);
                    let got = s > 0.0;
                    if want != got {
                        updates.push((feats.to_vec(), if want { 1.0 } else { -1.0 }));
                    }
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
        let denom = step.max(1) as f32;
        for ((w, t), st) in self.weights.iter_mut().zip(&totals).zip(&stamps) {
            *w = (t + step.saturating_sub(*st) as f32 * *w) / denom;
        }
    }

    /// Splits `text` into sentences (trimmed, zero-copy, in order).
    #[must_use]
    pub fn split<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let ws = words(text, &self.tokenizer);
        let t = self.threshold;
        let ends = self.walk(&ws, |_, _, s| s > t);
        let mut out = Vec::new();
        let mut start = 0usize;
        for (w, &e) in ws.iter().zip(&ends) {
            if e {
                if let Some(s) = text
                    .get(start..w.end)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    out.push(s);
                }
                start = w.end;
            }
        }
        if let Some(s) = text.get(start..).map(str::trim).filter(|s| !s.is_empty()) {
            out.push(s);
        }
        out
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
        if self.threshold != 0.0 {
            out.extend_from_slice(THRESHOLD_TAG);
            out.extend_from_slice(&self.threshold.to_le_bytes());
        }
        if !self.clusters.is_empty() {
            out.extend_from_slice(CLUSTER_TAG);
            out.extend_from_slice(
                &u32::try_from(self.clusters.columns)
                    .unwrap_or(0)
                    .to_le_bytes(),
            );
            out.extend_from_slice(
                &u32::try_from(self.clusters.rows.len())
                    .unwrap_or(0)
                    .to_le_bytes(),
            );
            for (word, ids) in &self.clusters.rows {
                out.extend_from_slice(&u16::try_from(word.len()).unwrap_or(0).to_le_bytes());
                out.extend_from_slice(word.as_bytes());
                for id in ids {
                    out.extend_from_slice(&id.to_le_bytes());
                }
            }
        }
        out
    }

    /// Loads a model written by [`to_bytes`](Self::to_bytes), on `tokenizer`.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] for a truncated or foreign file.
    pub fn from_bytes_with(bytes: &[u8], tokenizer: Tokenizer) -> Result<Self> {
        let bad = |m: &str| Error::InvalidInput(format!("sentence model: {m}"));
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
        let mut weights = vec![0.0f32; size];
        for k in 0..count {
            let o = 16 + k * 8;
            let i = u32_at(o)? as usize;
            *weights
                .get_mut(i)
                .ok_or_else(|| bad("index out of range"))? = f32::from_bits(u32_at(o + 4)?);
        }
        let (threshold, clusters) =
            read_sections(bytes.get(end..).unwrap_or(&[])).ok_or_else(|| bad("bad section"))?;
        Ok(Self {
            weights,
            mask: size - 1,
            tokenizer,
            clusters,
            threshold,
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

/// Optional sections after the weights: threshold, then clusters.
fn read_sections(mut b: &[u8]) -> Option<(f32, ClusterTable)> {
    let mut threshold = 0.0f32;
    let mut clusters = ClusterTable::default();
    let take = |b: &mut &[u8], n: usize| -> Option<Vec<u8>> {
        let (h, t) = (b.get(..n)?, b.get(n..)?);
        let v = h.to_vec();
        *b = t;
        Some(v)
    };
    let u32_of = |v: Vec<u8>| -> Option<u32> { Some(u32::from_le_bytes(v.try_into().ok()?)) };
    if b.starts_with(THRESHOLD_TAG) {
        take(&mut b, 4)?;
        threshold = f32::from_bits(u32_of(take(&mut b, 4)?)?);
        if !threshold.is_finite() {
            return None;
        }
    }
    if b.starts_with(CLUSTER_TAG) {
        take(&mut b, 4)?;
        let columns = u32_of(take(&mut b, 4)?)? as usize;
        let n = u32_of(take(&mut b, 4)?)? as usize;
        if columns == 0 || columns > 16 || n > (1 << 24) {
            return None;
        }
        let mut rows = Vec::with_capacity(n.min(1 << 20));
        for _ in 0..n {
            let len = usize::from(u16::from_le_bytes(take(&mut b, 2)?.try_into().ok()?));
            let word = String::from_utf8(take(&mut b, len)?).ok()?;
            let mut ids = Vec::with_capacity(columns);
            for _ in 0..columns {
                ids.push(u32_of(take(&mut b, 4)?)?);
            }
            rows.push((word, ids));
        }
        if !rows.windows(2).all(|w| w[0].0 < w[1].0) {
            return None;
        }
        clusters = ClusterTable { columns, rows };
    }
    b.is_empty().then_some((threshold, clusters))
}

/// Reads training documents: one document per line, its sentences separated
/// by tab characters, each sentence as written (a trailing space is kept).
#[must_use]
pub fn parse_sentence_docs(text: &str) -> Vec<Vec<String>> {
    text.lines()
        .map(|l| l.trim_end_matches('\r'))
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split('\t').map(str::to_owned).collect())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn docs() -> Vec<Vec<&'static str>> {
        vec![
            vec!["ฉันกินข้าว ที่บ้าน ", "เขาไปตลาด"],
            vec!["วันนี้ฝนตก ", "ฉันอยู่บ้าน ", "เขาไปตลาด"],
            vec!["ฉันกินข้าว", "เขาไปตลาด"],
            vec!["เขาไปตลาด ซื้อข้าว ", "ฉันอยู่บ้าน"],
        ]
    }

    #[test]
    fn learns_sentence_ends_with_and_without_spaces() {
        let mut m = SentenceSegmenter::with_tokenizer(Tokenizer::new(), 1 << 14);
        m.train(&docs(), 30);
        assert_eq!(
            m.split("ฉันกินข้าว ที่บ้าน เขาไปตลาด"),
            vec!["ฉันกินข้าว ที่บ้าน", "เขาไปตลาด"]
        );
        assert_eq!(m.split("ฉันกินข้าวเขาไปตลาด"), vec!["ฉันกินข้าว", "เขาไปตลาด"]);
        assert!(m.split("").is_empty());
        let back = SentenceSegmenter::from_bytes(&m.to_bytes()).expect("roundtrip");
        assert_eq!(back.weights, m.weights);
        let mut cut = m.to_bytes();
        cut.pop();
        assert!(SentenceSegmenter::from_bytes(&cut).is_err());
        assert!(SentenceSegmenter::from_bytes(b"nope").is_err());

        let table = ClusterTable::parse("ข้าว\t1\nตลาด\t1\nบ้าน\t2\n").expect("clusters");
        let mut c =
            SentenceSegmenter::with_tokenizer(Tokenizer::new(), 1 << 14).with_clusters(table);
        c.train(&docs(), 30);
        c.set_threshold(-0.5);
        let back = SentenceSegmenter::from_bytes(&c.to_bytes()).expect("roundtrip clusters");
        assert_eq!(back.threshold(), -0.5);
        assert_eq!(back.split("ฉันกินข้าวเขาไปตลาด"), c.split("ฉันกินข้าวเขาไปตลาด"));
        let mut cut = c.to_bytes();
        cut.pop();
        assert!(SentenceSegmenter::from_bytes(&cut).is_err());
    }

    #[test]
    fn parses_tab_separated_documents() {
        let d = parse_sentence_docs("ก ข \tค\n\nง\r\n");
        assert_eq!(
            d,
            vec![
                vec!["ก ข ".to_string(), "ค".to_string()],
                vec!["ง".to_string()]
            ]
        );
    }
}
