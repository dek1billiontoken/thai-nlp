//! Neural Thai sentence segmentation: a [`CharCnn`] that labels the last
//! character of every sentence. It reads characters and, when trained with
//! dictionary features, the word boundaries around each character (TCC,
//! `newmm`, longest dictionary word ending / starting there), so it handles
//! text with or without spaces and punctuation alike.

use std::fs;
use std::path::Path;
use std::thread;

use crate::error::{Error, Result};
use crate::nn::{char_id, CharCnn, CnnConfig, TrainConfig};
use crate::segmenter::Ctx;
use crate::tokenizer::Tokenizer;

const MAGIC: &[u8; 8] = b"TNLPSNN2";
/// Older layout without the window.
const MAGIC_V1: &[u8; 8] = b"TNLPSNN1";
/// Character rows of the embedding table.
const CHAR_ROWS: usize = 1024;
/// Positions read per character with dictionary features.
const FEAT_SLOTS: usize = 4;
/// Feature rows after the characters: 4 boundary kinds, 8 + 8 length buckets.
const FEAT_ROWS: usize = 20;

/// Neural sentence segmenter. See the module documentation.
#[derive(Debug, Clone)]
pub struct SentenceNet {
    cnn: CharCnn,
    threshold: f32,
    /// an end must have the highest logit within this many characters
    window: u32,
    /// dictionary for the features; `None` for a characters-only network
    tok: Option<Tokenizer>,
}

/// Length bucket of a dictionary word (0 = none).
fn bucket(len: u8) -> u32 {
    match len {
        0..=4 => u32::from(len),
        5..=6 => 5,
        7..=9 => 6,
        _ => 7,
    }
}

/// Embedding ids of `text`, `FEAT_SLOTS` per character when `tok` is given.
fn text_ids(text: &str, tok: Option<&Tokenizer>) -> Vec<u32> {
    let cid = |c: char| u32::try_from(char_id(c, CHAR_ROWS)).unwrap_or(0);
    let Some(tok) = tok else {
        return text.chars().map(cid).collect();
    };
    let ctx = Ctx::new(text, tok);
    let base = CHAR_ROWS as u32;
    let mut ids = Vec::with_capacity(ctx.chars.len() * FEAT_SLOTS);
    for (t, &c) in ctx.chars.iter().enumerate() {
        // the boundary after character t
        let at = |v: &[bool]| u32::from(v.get(t + 1).copied().unwrap_or(true));
        let len = |v: &[u8]| bucket(v.get(t + 1).copied().unwrap_or(0));
        ids.push(cid(c));
        ids.push(base + at(&ctx.tcc) * 2 + at(&ctx.newmm));
        ids.push(base + 4 + len(&ctx.dict_end));
        ids.push(base + 12 + len(&ctx.dict_start));
    }
    ids
}

/// Characters and labels of a training document given as its sentences:
/// 1 on the last non-space character of each sentence but the last, 2
/// (ignored) on the document's last character, 0 elsewhere.
fn sample<S: AsRef<str>>(sents: &[S]) -> (Vec<char>, Vec<u8>) {
    let mut chars = Vec::new();
    let mut labels = Vec::new();
    for s in sents {
        let s = s.as_ref();
        let cs: Vec<char> = s.chars().collect();
        let last = cs.iter().rposition(|c| !c.is_whitespace());
        for (i, &c) in cs.iter().enumerate() {
            chars.push(c);
            labels.push(u8::from(Some(i) == last));
        }
    }
    if let Some(p) = labels.iter().rposition(|&l| l == 1) {
        // the document's end is not a decision
        if chars.iter().skip(p + 1).all(|c| c.is_whitespace()) {
            labels[p] = 2;
        }
    }
    (chars, labels)
}

/// Punctuation dropped from the speech-like variant of a partial document.
pub(crate) fn is_punct(c: char) -> bool {
    c.is_ascii_punctuation()
        || matches!(
            c,
            '\u{2010}'..='\u{2027}' | '\u{0E2F}' | '\u{0E4F}' | '\u{0E5A}' | '\u{0E5B}'
        )
        || matches!(c, '«' | '»' | '\u{3000}'..='\u{303F}')
}

/// Removes the characters `drop` matches; a dropped character's label moves
/// to the kept character before it (1 over 2 over 0).
fn drop_chars(chars: &[char], labels: &[u8], drop: impl Fn(char) -> bool) -> (Vec<char>, Vec<u8>) {
    let rank = |l: u8| match l {
        1 => 2,
        2 => 1,
        _ => 0,
    };
    let mut c2 = Vec::with_capacity(chars.len());
    let mut l2: Vec<u8> = Vec::with_capacity(chars.len());
    for (&c, &l) in chars.iter().zip(labels) {
        if drop(c) {
            if let Some(prev) = l2.last_mut() {
                if rank(l) > rank(*prev) {
                    *prev = l;
                }
            }
        } else {
            c2.push(c);
            l2.push(l);
        }
    }
    (c2, l2)
}

/// Characters and labels of a document whose sentence ends are known only
/// at paragraph ends (Wikipedia paragraphs, for example): 1 on the last
/// character of every paragraph but the last, 2 (unknown) on a character
/// followed by whitespace inside a paragraph, 0 elsewhere. `variant` 1 drops
/// whitespace, 2 also punctuation (speech-recognition style).
fn sample_partial<S: AsRef<str>>(paras: &[S], variant: usize) -> (Vec<char>, Vec<u8>) {
    let mut chars = Vec::new();
    let mut labels = Vec::new();
    let paras: Vec<&str> = paras
        .iter()
        .map(|p| p.as_ref().trim())
        .filter(|p| !p.is_empty())
        .collect();
    for (k, p) in paras.iter().enumerate() {
        let cs: Vec<char> = p.chars().collect();
        for (i, &c) in cs.iter().enumerate() {
            chars.push(c);
            let l = if c.is_whitespace() {
                0
            } else if i + 1 == cs.len() {
                if k + 1 == paras.len() {
                    2
                } else {
                    1
                }
            } else if cs.get(i + 1).is_some_and(|n| n.is_whitespace()) {
                2
            } else {
                0
            };
            labels.push(l);
        }
        if k + 1 < paras.len() {
            chars.push(' ');
            labels.push(0);
        }
    }
    match variant {
        1 => drop_chars(&chars, &labels, char::is_whitespace),
        2 => drop_chars(&chars, &labels, |c| c.is_whitespace() || is_punct(c)),
        _ => (chars, labels),
    }
}

impl SentenceNet {
    /// Trains a new network on documents given as their sentences
    /// (see [`parse_sentence_docs`](crate::parse_sentence_docs)) and on
    /// `partial` documents given as paragraphs, whose sentence ends are known
    /// only at paragraph ends (each in turn as written, without whitespace,
    /// and without whitespace or punctuation). With `dict_features` every
    /// character also reads the dictionary evidence around it (the shape's
    /// `vocab` and `slots` are then set to match).
    pub fn train<S: AsRef<str> + Sync>(
        docs: &[Vec<S>],
        partial: &[Vec<S>],
        shape: CnnConfig,
        dict_features: bool,
        cfg: TrainConfig,
        mut log: impl FnMut(&str),
    ) -> Self {
        let tok = dict_features.then(Tokenizer::new);
        let shape = CnnConfig {
            vocab: CHAR_ROWS + if dict_features { FEAT_ROWS } else { 0 },
            slots: if dict_features { FEAT_SLOTS } else { 1 },
            ..shape
        };
        let threads = cfg.threads.max(1);
        // (document, is partial, index)
        let all: Vec<(&[S], bool, usize)> = docs
            .iter()
            .map(|d| (d.as_slice(), false))
            .chain(partial.iter().map(|d| (d.as_slice(), true)))
            .enumerate()
            .map(|(i, (d, p))| (d, p, i))
            .collect();
        let per = all.len().div_ceil(threads).max(1);
        let samples: Vec<(Vec<u32>, Vec<u8>)> = thread::scope(|sc| {
            let hs: Vec<_> = all
                .chunks(per)
                .map(|part| {
                    let tok = tok.as_ref();
                    sc.spawn(move || {
                        part.iter()
                            .map(|&(d, p, i)| {
                                if p {
                                    sample_partial(d, i % 3)
                                } else {
                                    sample(d)
                                }
                            })
                            .filter(|s| !s.0.is_empty())
                            .map(|(c, l)| (text_ids(&c.iter().collect::<String>(), tok), l))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            hs.into_iter()
                .filter_map(|h| h.join().ok())
                .flatten()
                .collect()
        });
        log(&format!("features for {} documents ready", samples.len()));
        let mut cnn = CharCnn::new(shape, cfg.seed);
        cnn.train_ids(&samples, cfg, log);
        Self {
            cnn,
            threshold: 0.0,
            window: 0,
            tok,
        }
    }

    /// Per-character log-odds that a sentence ends after the character.
    #[must_use]
    pub fn logits(&self, text: &str) -> Vec<f32> {
        self.cnn.logits_ids(&text_ids(text, self.tok.as_ref()))
    }

    /// Log-odds threshold above which a sentence ends (default 0).
    #[must_use]
    pub fn threshold(&self) -> f32 {
        self.threshold
    }

    /// Sets the threshold (saved with the model).
    pub fn set_threshold(&mut self, t: f32) {
        self.threshold = t;
    }

    /// Non-maximum suppression window: a sentence ends only where the logit
    /// is the highest within this many characters on each side (0: off).
    #[must_use]
    pub fn window(&self) -> u32 {
        self.window
    }

    /// Sets the suppression window (saved with the model).
    pub fn set_window(&mut self, w: u32) {
        self.window = w;
    }

    /// Indices of the characters a sentence ends after.
    fn ends(&self, chars: &[char], logits: &[f32]) -> Vec<usize> {
        let w = self.window as usize;
        let score = |i: usize| {
            if chars.get(i).is_none_or(|c| c.is_whitespace()) {
                f32::NEG_INFINITY
            } else {
                logits.get(i).copied().unwrap_or(f32::NEG_INFINITY)
            }
        };
        (0..chars.len())
            .filter(|&i| {
                let z = score(i);
                z > self.threshold
                    // ties go to the earlier position
                    && (i.saturating_sub(w)..i).all(|j| score(j) < z)
                    && (i + 1..=(i + w).min(chars.len().saturating_sub(1))).all(|j| score(j) <= z)
            })
            .collect()
    }

    /// The underlying network.
    #[must_use]
    pub fn network(&self) -> &CharCnn {
        &self.cnn
    }

    /// Splits `text` into sentences (trimmed, zero-copy, in order).
    #[must_use]
    pub fn split<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let chars: Vec<(usize, char)> = text.char_indices().collect();
        let cs: Vec<char> = chars.iter().map(|&(_, c)| c).collect();
        let logits = self.logits(text);
        let mut out = Vec::new();
        let mut start = 0usize;
        for i in self.ends(&cs, &logits) {
            let Some(&(b, c)) = chars.get(i) else {
                continue;
            };
            let end = b + c.len_utf8();
            if let Some(s) = text
                .get(start..end)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                out.push(s);
                start = end;
            }
        }
        if let Some(s) = text.get(start..).map(str::trim).filter(|s| !s.is_empty()) {
            out.push(s);
        }
        out
    }

    /// Model bytes: magic, threshold, window, then the network.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        out.extend_from_slice(&self.threshold.to_le_bytes());
        out.extend_from_slice(&self.window.to_le_bytes());
        out.extend_from_slice(&self.cnn.to_bytes());
        out
    }

    /// True when `bytes` starts like a [`SentenceNet`] model.
    #[must_use]
    pub fn is_model(bytes: &[u8]) -> bool {
        bytes.starts_with(MAGIC) || bytes.starts_with(MAGIC_V1)
    }

    /// Parses [`to_bytes`](Self::to_bytes) output.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] for a truncated or foreign file.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let bad = |m: &str| Error::InvalidInput(format!("sentence net: {m}"));
        if !Self::is_model(bytes) {
            return Err(bad("bad magic"));
        }
        let threshold = bytes
            .get(8..12)
            .and_then(|s| s.try_into().ok())
            .map(f32::from_le_bytes)
            .filter(|t| t.is_finite())
            .ok_or_else(|| bad("truncated"))?;
        let (window, body) = if bytes.starts_with(MAGIC_V1) {
            (0, 12)
        } else {
            let w = bytes
                .get(12..16)
                .and_then(|s| s.try_into().ok())
                .map(u32::from_le_bytes)
                .filter(|&w| w <= 1024)
                .ok_or_else(|| bad("truncated"))?;
            (w, 16)
        };
        let rest = bytes.get(body..).unwrap_or(&[]);
        let (cnn, used) = CharCnn::from_bytes(rest)?;
        if used != rest.len() {
            return Err(bad("trailing bytes"));
        }
        let tok = (cnn.config().slots > 1).then(Tokenizer::new);
        if tok.is_some()
            && (cnn.config().slots != FEAT_SLOTS || cnn.config().vocab != CHAR_ROWS + FEAT_ROWS)
        {
            return Err(bad("unknown feature layout"));
        }
        Ok(Self {
            cnn,
            threshold,
            window,
            tok,
        })
    }

    /// Writes the model to `path`.
    ///
    /// # Errors
    /// I/O errors.
    pub fn save_to_file<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        fs::write(path, self.to_bytes()).map_err(Error::Io)
    }

    /// Reads a model from `path`.
    ///
    /// # Errors
    /// I/O errors or an invalid model.
    pub fn load_from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        Self::from_bytes(&fs::read(path).map_err(Error::Io)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suppression_keeps_local_maxima() {
        let docs = vec![vec!["กข ", "คง"]];
        let tc = TrainConfig {
            epochs: 1,
            threads: 1,
            ..TrainConfig::default()
        };
        let shape = CnnConfig {
            dim: 4,
            layers: 1,
            ..CnnConfig::default()
        };
        let mut m = SentenceNet::train(&docs, &[], shape, false, tc, |_| {});
        m.set_threshold(0.0);
        let chars: Vec<char> = "abcd efgh".chars().collect();
        let logits = [1.0, 3.0, 2.0, 0.5, 9.0, 1.0, 1.0, 4.0, -1.0];
        assert_eq!(m.ends(&chars, &logits), vec![0, 1, 2, 3, 5, 6, 7]);
        m.set_window(1);
        assert_eq!(m.ends(&chars, &logits), vec![1, 5, 7]);
        m.set_window(2);
        assert_eq!(m.ends(&chars, &logits), vec![1, 7]);
    }

    #[test]
    fn labels_partial_documents() {
        let (c, l) = sample_partial(&["ab, c", "d e"], 0);
        assert_eq!(c.iter().collect::<String>(), "ab, c d e");
        assert_eq!(l, vec![0, 0, 2, 0, 1, 0, 2, 0, 2]);
        let (c, l) = sample_partial(&["ab, c", "d e"], 1);
        assert_eq!(c.iter().collect::<String>(), "ab,cde");
        assert_eq!(l, vec![0, 0, 2, 1, 2, 2]);
        let (c, l) = sample_partial(&["ab, c.", "d e"], 2);
        assert_eq!(c.iter().collect::<String>(), "abcde");
        assert_eq!(l, vec![0, 2, 1, 2, 2]);
    }

    #[test]
    fn labels_sentence_ends_and_roundtrips() {
        let (c, l) = sample(&["ab c ", "de"]);
        assert_eq!(c.iter().collect::<String>(), "ab c de");
        assert_eq!(l, vec![0, 0, 0, 1, 0, 0, 2]);
        let (_, l) = sample(&["ab"]);
        assert_eq!(l, vec![0, 2]);
        let docs = vec![vec!["กข ", "คง"], vec!["จฉ ", "ชซ"]];
        let tc = TrainConfig {
            epochs: 2,
            threads: 1,
            ..TrainConfig::default()
        };
        for feats in [false, true] {
            let shape = CnnConfig {
                dim: 4,
                layers: 1,
                ..CnnConfig::default()
            };
            let mut m = SentenceNet::train(&docs, &docs, shape, feats, tc, |_| {});
            assert_eq!(m.network().config().slots, if feats { 4 } else { 1 });
            m.set_threshold(-1.5);
            m.set_window(3);
            let back = SentenceNet::from_bytes(&m.to_bytes()).expect("roundtrip");
            assert_eq!(back.threshold(), -1.5);
            assert_eq!(back.window(), 3);
            assert_eq!(back.split("กข คง"), m.split("กข คง"));
            assert_eq!(m.logits("กข คง").len(), 5);
            assert!(SentenceNet::from_bytes(&m.to_bytes()[..20]).is_err());
        }
    }
}
