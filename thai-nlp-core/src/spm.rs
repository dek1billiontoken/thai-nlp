//! SentencePiece Unigram tokenizer (std only), compatible with the XLM-R
//! family's `tokenizer.json` for Thai and Latin text: the normalization the
//! model was trained with (whitespace runs and zero-width characters become
//! one space, `ำ` becomes `ํา`, full-width ASCII becomes ASCII, `…` becomes
//! `...`), the `▁` word prefix, and the most likely segmentation by Viterbi
//! over piece scores. Every token keeps the byte span of the original text
//! it covers, so labels can be moved between characters and tokens.

use std::collections::HashMap;
use std::ops::Range;

use crate::error::{Error, Result};
use crate::json::Json;

/// The word-start marker.
const META: char = '\u{2581}';
/// Score of an unknown character, below every piece.
const UNK_PENALTY: f32 = 10.0;

/// A SentencePiece Unigram vocabulary.
#[derive(Debug, Clone)]
pub struct Unigram {
    pieces: Vec<String>,
    scores: Vec<f32>,
    index: HashMap<String, u32>,
    max_chars: usize,
    unk: u32,
    min_score: f32,
}

/// One token: its id and the byte range of the original text it covers
/// (empty for a lone `▁`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    pub id: u32,
    pub span: Range<usize>,
}

/// Normalized characters with the original byte range of each.
fn normalize_spans(text: &str) -> Vec<(char, Range<usize>)> {
    let mut out: Vec<(char, Range<usize>)> = Vec::with_capacity(text.len());
    let mut push = |c: char, r: Range<usize>| {
        if c == ' ' {
            // whitespace runs collapse to one space
            if out.last().is_some_and(|(p, _)| *p == ' ') {
                return;
            }
        }
        out.push((c, r));
    };
    for (b, c) in text.char_indices() {
        let r = b..b + c.len_utf8();
        let u = c as u32;
        match c {
            '\u{0E33}' => {
                push('\u{0E4D}', r.clone());
                push('\u{0E32}', r);
            }
            // format and control characters are dropped
            '\u{00AD}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2061}'..='\u{2064}'
            | '\u{206A}'..='\u{206F}' => {}
            c if c.is_control() && !c.is_whitespace() => {}
            '\u{2103}' => {
                push('\u{00B0}', r.clone());
                push('C', r);
            }
            '\u{2026}' => {
                for _ in 0..3 {
                    push('.', r.clone());
                }
            }
            c if c.is_whitespace()
                || matches!(c, '\u{200B}'..='\u{200F}' | '\u{2060}' | '\u{FEFF}') =>
            {
                push(' ', r);
            }
            _ if (0xFF01..=0xFF5E).contains(&u) => {
                push(char::from_u32(u - 0xFEE0).unwrap_or(c), r);
            }
            _ => push(c, r),
        }
    }
    out
}

impl Unigram {
    /// Reads the Unigram model of a Hugging Face `tokenizer.json`.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] if it is not a Unigram tokenizer.
    pub fn from_tokenizer_json(text: &str) -> Result<Self> {
        let bad = |m: &str| Error::InvalidInput(format!("tokenizer.json: {m}"));
        let json = Json::parse(text)?;
        let model = json.get("model").ok_or_else(|| bad("no model"))?;
        if model.get("type").and_then(Json::as_str) != Some("Unigram") {
            return Err(bad("not a Unigram model"));
        }
        let vocab = model
            .get("vocab")
            .and_then(Json::as_array)
            .ok_or_else(|| bad("no vocab"))?;
        let mut pieces = Vec::with_capacity(vocab.len());
        let mut scores = Vec::with_capacity(vocab.len());
        for e in vocab {
            let pair = e.as_array().ok_or_else(|| bad("bad vocab entry"))?;
            let p = pair
                .first()
                .and_then(Json::as_str)
                .ok_or_else(|| bad("bad piece"))?;
            let s = pair
                .get(1)
                .and_then(Json::as_f64)
                .ok_or_else(|| bad("bad score"))?;
            pieces.push(p.to_string());
            scores.push(s as f32);
        }
        let unk = model.get("unk_id").and_then(Json::as_usize).unwrap_or(0);
        Self::new(pieces, scores, u32::try_from(unk).unwrap_or(0))
    }

    /// A vocabulary from pieces and their log-probability scores.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] if the lengths differ or `unk` is out of range.
    pub fn new(pieces: Vec<String>, scores: Vec<f32>, unk: u32) -> Result<Self> {
        if pieces.len() != scores.len() || unk as usize >= pieces.len() {
            return Err(Error::InvalidInput("unigram: bad vocabulary".into()));
        }
        let mut index = HashMap::with_capacity(pieces.len());
        let mut max_chars = 1;
        for (i, p) in pieces.iter().enumerate() {
            // control pieces (<s>, </s>, <pad>, <unk>) never match text
            if p.starts_with('<') && p.ends_with('>') && p.len() > 2 {
                continue;
            }
            index
                .entry(p.clone())
                .or_insert(u32::try_from(i).unwrap_or(0));
            max_chars = max_chars.max(p.chars().count());
        }
        let min_score = scores.iter().copied().fold(0.0f32, f32::min);
        Ok(Self {
            pieces,
            scores,
            index,
            max_chars: max_chars.min(64),
            unk,
            min_score,
        })
    }

    /// Number of pieces.
    #[must_use]
    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    /// True for an empty vocabulary.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    /// The piece of an id.
    #[must_use]
    pub fn piece(&self, id: u32) -> Option<&str> {
        self.pieces.get(id as usize).map(String::as_str)
    }

    /// The id of a piece.
    #[must_use]
    pub fn id(&self, piece: &str) -> Option<u32> {
        self.index.get(piece).copied()
    }

    /// The pieces and scores (for saving a pruned copy).
    #[must_use]
    pub fn parts(&self) -> (&[String], &[f32], u32) {
        (&self.pieces, &self.scores, self.unk)
    }

    /// Tokenizes `text` (without `<s>` / `</s>`).
    #[must_use]
    pub fn encode(&self, text: &str) -> Vec<Token> {
        let norm = normalize_spans(text);
        // words: "▁" + characters up to the next space
        let mut out = Vec::new();
        let mut word: Vec<(char, Range<usize>)> = Vec::new();
        let start_of = |i: usize| norm.get(i).map_or(text.len(), |(_, r)| r.start);
        let mut i = 0;
        // a leading space is the first word's marker
        if norm.first().is_some_and(|(c, _)| *c == ' ') {
            i = 1;
        }
        let first = start_of(i);
        word.push((META, first..first));
        while i < norm.len() {
            let (c, r) = &norm[i];
            if *c == ' ' {
                self.encode_word(&word, &mut out);
                word.clear();
                let s = start_of(i + 1);
                word.push((META, s..s));
            } else {
                word.push((*c, r.clone()));
            }
            i += 1;
        }
        if !(word.len() == 1 && norm.is_empty()) {
            self.encode_word(&word, &mut out);
        }
        out
    }

    /// Viterbi segmentation of one word (its characters with spans).
    fn encode_word(&self, word: &[(char, Range<usize>)], out: &mut Vec<Token>) {
        let n = word.len();
        // best[i]: score and (start, id) of the last piece of the best path to i
        let mut best: Vec<(f32, usize, u32)> = vec![(f32::NEG_INFINITY, 0, 0); n + 1];
        best[0].0 = 0.0;
        let mut buf = String::new();
        for s in 0..n {
            if best[s].0 == f32::NEG_INFINITY {
                continue;
            }
            buf.clear();
            let mut matched_one = false;
            for e in s..n.min(s + self.max_chars) {
                buf.push(word[e].0);
                if let Some(&id) = self.index.get(buf.as_str()) {
                    let sc = best[s].0 + self.scores[id as usize];
                    if sc > best[e + 1].0 {
                        best[e + 1] = (sc, s, id);
                    }
                    if e == s {
                        matched_one = true;
                    }
                }
            }
            if !matched_one {
                let sc = best[s].0 + self.min_score - UNK_PENALTY;
                if sc > best[s + 1].0 {
                    best[s + 1] = (sc, s, self.unk);
                }
            }
        }
        let mut toks = Vec::new();
        let mut e = n;
        while e > 0 {
            let (_, s, id) = best[e];
            let span = word[s].1.start..word[e - 1].1.end;
            toks.push(Token { id, span });
            e = s;
        }
        toks.reverse();
        // consecutive unknowns become one
        for t in toks {
            if t.id == self.unk {
                if let Some(last) = out.last_mut().filter(|l: &&mut Token| l.id == self.unk) {
                    last.span.end = t.span.end;
                    continue;
                }
            }
            out.push(t);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vocab() -> Unigram {
        let p = [
            ("<s>", 0.0),
            ("<pad>", 0.0),
            ("</s>", 0.0),
            ("<unk>", 0.0),
            ("\u{2581}", -3.0),
            ("\u{2581}ab", -2.0),
            ("a", -4.0),
            ("b", -4.0),
            ("c", -4.0),
            ("bc", -3.0),
            ("\u{2581}c", -5.0),
            ("น้\u{0E4D}า", -2.0),
        ];
        Unigram::new(
            p.iter().map(|x| x.0.to_string()).collect(),
            p.iter().map(|x| x.1).collect(),
            3,
        )
        .expect("vocab")
    }

    #[test]
    fn segments_with_spans() {
        let v = vocab();
        let ids = |t: &str| {
            v.encode(t)
                .iter()
                .map(|x| v.piece(x.id).unwrap_or("?").to_string())
                .collect::<Vec<_>>()
        };
        assert_eq!(ids("abc"), ["▁ab", "c"]);
        assert_eq!(ids("  abc  c "), ["▁ab", "c", "▁c", "▁"]);
        assert_eq!(ids("น้ำ"), ["▁", "น้ํา"]);
        assert_eq!(ids("xyz"), ["▁", "<unk>"]);
        let t = v.encode("ab น้ำ");
        assert_eq!(t[0].span, 0..2);
        assert_eq!(t[1].span, 3..3);
        assert_eq!(t[2].span, 3..12);
        assert!(v.encode("").is_empty());
    }
}
