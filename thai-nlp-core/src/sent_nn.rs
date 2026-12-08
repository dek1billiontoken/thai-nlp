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

const MAGIC: &[u8; 8] = b"TNLPSNN1";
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

impl SentenceNet {
    /// Trains a new network on documents given as their sentences
    /// (see [`parse_sentence_docs`](crate::parse_sentence_docs)). With
    /// `dict_features` every character also reads the dictionary evidence
    /// around it (the shape's `vocab` and `slots` are then set to match).
    pub fn train<S: AsRef<str> + Sync>(
        docs: &[Vec<S>],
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
        let per = docs.len().div_ceil(threads).max(1);
        let samples: Vec<(Vec<u32>, Vec<u8>)> = thread::scope(|sc| {
            let hs: Vec<_> = docs
                .chunks(per)
                .map(|part| {
                    let tok = tok.as_ref();
                    sc.spawn(move || {
                        part.iter()
                            .map(|d| sample(d))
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

    /// The underlying network.
    #[must_use]
    pub fn network(&self) -> &CharCnn {
        &self.cnn
    }

    /// Splits `text` into sentences (trimmed, zero-copy, in order).
    #[must_use]
    pub fn split<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let chars: Vec<(usize, char)> = text.char_indices().collect();
        let logits = self.logits(text);
        let mut out = Vec::new();
        let mut start = 0usize;
        for (i, &(b, c)) in chars.iter().enumerate() {
            if c.is_whitespace() || logits.get(i).is_none_or(|&z| z <= self.threshold) {
                continue;
            }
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

    /// Model bytes: magic, threshold, then the network.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        out.extend_from_slice(&self.threshold.to_le_bytes());
        out.extend_from_slice(&self.cnn.to_bytes());
        out
    }

    /// True when `bytes` starts like a [`SentenceNet`] model.
    #[must_use]
    pub fn is_model(bytes: &[u8]) -> bool {
        bytes.starts_with(MAGIC)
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
        let rest = bytes.get(12..).unwrap_or(&[]);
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
            let mut m = SentenceNet::train(&docs, shape, feats, tc, |_| {});
            assert_eq!(m.network().config().slots, if feats { 4 } else { 1 });
            m.set_threshold(-1.5);
            let back = SentenceNet::from_bytes(&m.to_bytes()).expect("roundtrip");
            assert_eq!(back.threshold(), -1.5);
            assert_eq!(back.split("กข คง"), m.split("กข คง"));
            assert_eq!(m.logits("กข คง").len(), 5);
            assert!(SentenceNet::from_bytes(&m.to_bytes()[..20]).is_err());
        }
    }
}
