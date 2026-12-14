//! Thai sentence segmentation with a fine-tuned transformer ([`Bert`]): a
//! binary head on every token says whether a sentence ends with it. Long
//! texts are read in overlapping windows; each token takes its logit from
//! the window where it sits farthest from an edge.

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use crate::bert::{Bert, BertTrainConfig, IGNORE};
use crate::error::{Error, Result};
use crate::sent_nn::is_punct;
use crate::spm::Token;

const MAGIC: &[u8; 8] = b"TNLPSBT1";
/// Tokens per window, `<s>` and `</s>` included.
const WINDOW: usize = 256;
/// Tokens of context kept on each side of an inference window's centre.
const MARGIN: usize = 48;

/// Transformer sentence segmenter. See the module documentation.
#[derive(Debug, Clone)]
pub struct SentenceBert {
    bert: Bert,
    threshold: f32,
    /// an end must have the highest logit within this many tokens
    window: u32,
}

/// Token ids and labels of a document given as its sentences: 1 on a
/// token a sentence ends in, [`IGNORE`] on the document's last one.
/// `variant` 0 joins the sentences as given, 1 trims them and joins them
/// with one space, 2 drops whitespace and punctuation (speech-like).
fn doc_sample<S: AsRef<str>>(bert: &Bert, sents: &[S], variant: usize) -> (Vec<u32>, Vec<u8>) {
    let mut text = String::new();
    let mut ends = Vec::new();
    for s in sents {
        let s = s.as_ref();
        match variant {
            1 => {
                let s = s.trim();
                if s.is_empty() {
                    continue;
                }
                if !text.is_empty() {
                    text.push(' ');
                }
                text.push_str(s);
                ends.push(text.len());
            }
            2 => {
                text.extend(s.chars().filter(|&c| !c.is_whitespace() && !is_punct(c)));
                ends.push(text.len());
            }
            _ => {
                let base = text.len();
                text.push_str(s);
                ends.push(base + s.trim_end().len());
            }
        }
    }
    ends.dedup();
    let last = ends.pop();
    label_tokens(&bert.tokenize(&text), &ends, last, &[])
}

/// Labels tokens by byte offsets: 1 if an end in `ends` falls inside or at
/// the end of the token, [`IGNORE`] for `last` or an offset in `unknown`.
fn label_tokens(
    toks: &[Token],
    ends: &[usize],
    last: Option<usize>,
    unknown: &[usize],
) -> (Vec<u32>, Vec<u8>) {
    let ids = toks.iter().map(|t| t.id).collect();
    let labels = toks
        .iter()
        .map(|t| {
            let hit = |e: usize| t.span.start < e && e <= t.span.end;
            if last.is_some_and(hit) {
                IGNORE
            } else if ends.iter().any(|&e| hit(e)) {
                1
            } else if unknown.binary_search(&t.span.end).is_ok() {
                IGNORE
            } else {
                0
            }
        })
        .collect();
    (ids, labels)
}

/// Token ids and labels of paragraphs whose sentence ends are known only at
/// paragraph ends; a token followed by (removed) whitespace is unknown.
/// `variant` 1 drops whitespace, 2 also punctuation.
fn partial_sample<S: AsRef<str>>(bert: &Bert, paras: &[S], variant: usize) -> (Vec<u32>, Vec<u8>) {
    let mut text = String::new();
    let mut ends = Vec::new();
    let mut unknown = Vec::new();
    let paras: Vec<&str> = paras
        .iter()
        .map(|p| p.as_ref().trim())
        .filter(|p| !p.is_empty())
        .collect();
    for (k, p) in paras.iter().enumerate() {
        let mut pending_space = false;
        for c in p.chars() {
            let drop = match variant {
                1 => c.is_whitespace(),
                2 => c.is_whitespace() || is_punct(c),
                _ => false,
            };
            if c.is_whitespace() {
                pending_space = true;
            }
            if drop {
                continue;
            }
            if pending_space && !c.is_whitespace() {
                unknown.push(text.trim_end().len());
                pending_space = false;
            }
            text.push(c);
        }
        ends.push(text.trim_end().len());
        if k + 1 < paras.len() && variant == 0 {
            text.push(' ');
        }
    }
    let last = ends.pop();
    unknown.sort_unstable();
    unknown.dedup();
    label_tokens(&bert.tokenize(&text), &ends, last, &unknown)
}

/// Cuts a document into model inputs of at most [`WINDOW`] tokens.
fn windows(bert: &Bert, ids: &[u32], labels: &[u8]) -> Vec<(Vec<u32>, Vec<u8>)> {
    let w = WINDOW.min(bert.max_len()) - 2;
    ids.chunks(w)
        .zip(labels.chunks(w))
        .map(|(i, l)| {
            let mut lab = Vec::with_capacity(l.len() + 2);
            lab.push(IGNORE);
            lab.extend_from_slice(l);
            lab.push(IGNORE);
            (bert.wrap(i), lab)
        })
        .collect()
}

impl SentenceBert {
    /// Fine-tunes `base` (a one-logit [`Bert`]) on documents given as their
    /// sentences (in turn joined as given, with one space, or without
    /// whitespace and punctuation) and on `partial` documents given as paragraphs (each used
    /// as written, without whitespace, or without whitespace and punctuation).
    ///
    /// With `cfg.checkpoint_every`, `checkpoint(step, model)` receives the
    /// model so far (threshold 0, window 0).
    pub fn train<S: AsRef<str> + Sync>(
        base: Bert,
        docs: &[Vec<S>],
        partial: &[Vec<S>],
        cfg: BertTrainConfig,
        mut log: impl FnMut(&str),
        mut checkpoint: impl FnMut(usize, &[u8]),
    ) -> Self {
        let mut samples = Vec::new();
        for (k, d) in docs.iter().enumerate() {
            let (i, l) = doc_sample(&base, d, k % 3);
            samples.extend(windows(&base, &i, &l));
        }
        for (k, d) in partial.iter().enumerate() {
            let (i, l) = partial_sample(&base, d, k % 3);
            samples.extend(windows(&base, &i, &l));
        }
        let tokens: usize = samples.iter().map(|s| s.0.len()).sum();
        log(&format!("{} windows, {tokens} tokens", samples.len()));
        let mut bert = base;
        bert.train_with_checkpoints(&samples, cfg, log, |step, b| {
            checkpoint(step, &model_bytes(b, 0.0, 0));
        });
        Self {
            bert,
            threshold: 0.0,
            window: 0,
        }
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

    /// Suppression window in tokens (0: off).
    #[must_use]
    pub fn window(&self) -> u32 {
        self.window
    }

    /// Sets the suppression window (saved with the model).
    pub fn set_window(&mut self, w: u32) {
        self.window = w;
    }

    /// Tokens of `text` and the log-odds that a sentence ends with each.
    #[must_use]
    pub fn token_logits(&self, text: &str) -> (Vec<Token>, Vec<f32>) {
        let toks = self.bert.tokenize(text);
        let ids: Vec<u32> = toks.iter().map(|t| t.id).collect();
        let n = ids.len();
        let w = WINDOW.min(self.bert.max_len()) - 2;
        // the windows, each scored on its own thread
        let mut spans = Vec::new();
        let mut start = 0usize;
        loop {
            let end = (start + w).min(n);
            spans.push((start, end));
            if end == n {
                break;
            }
            start = end - 2 * MARGIN;
        }
        let threads = thread::available_parallelism()
            .map_or(1, |t| t.get())
            .min(spans.len());
        let next = AtomicUsize::new(0);
        let mut scored: Vec<(usize, Vec<f32>)> = thread::scope(|sc| {
            let workers: Vec<_> = (0..threads)
                .map(|_| {
                    sc.spawn(|| {
                        let mut mine = Vec::new();
                        loop {
                            let k = next.fetch_add(1, Ordering::Relaxed);
                            let Some(&(s, e)) = spans.get(k) else { break };
                            mine.push((k, self.bert.logits(&self.bert.wrap(&ids[s..e]))));
                        }
                        mine
                    })
                })
                .collect();
            workers
                .into_iter()
                .flat_map(|h| h.join().unwrap_or_default())
                .collect()
        });
        scored.sort_by_key(|(k, _)| *k);
        let mut out = vec![f32::NEG_INFINITY; n];
        for (k, lg) in scored {
            let (start, end) = spans[k];
            // keep the part away from the window's edges (all of it at the text's ends)
            let keep_from = if start == 0 { start } else { start + MARGIN };
            let keep_to = if end == n { n } else { end - MARGIN };
            for (i, o) in out.iter_mut().enumerate().take(keep_to).skip(keep_from) {
                if let Some(&z) = lg.get(i - start + 1) {
                    *o = z;
                }
            }
        }
        (toks, out)
    }

    /// Splits `text` into sentences (trimmed, zero-copy, in order).
    #[must_use]
    pub fn split<'a>(&self, text: &'a str) -> Vec<&'a str> {
        self.split_where(text, |_| true)
    }

    /// [`split`](Self::split), but a sentence may only end where a word
    /// ends: `word_ends` are byte offsets into `text` (for example from a
    /// word segmenter). A token that ends inside a word (the subword
    /// tokenizer can join the end of one word to the start of the next,
    /// as in `แต่ง|บ` for `แต่|งบ`) is never a sentence end, so the
    /// boundary moves to the best-scoring token that ends a word.
    #[must_use]
    pub fn split_at_words<'a>(&self, text: &'a str, word_ends: &[usize]) -> Vec<&'a str> {
        let mut ends = vec![false; text.len() + 1];
        for &e in word_ends {
            if let Some(slot) = ends.get_mut(e) {
                *slot = true;
            }
        }
        self.split_where(text, |end| ends.get(end).copied().unwrap_or(false))
    }

    fn split_where<'a, F: Fn(usize) -> bool>(&self, text: &'a str, may_end: F) -> Vec<&'a str> {
        let (toks, lg) = self.token_logits(text);
        let w = self.window as usize;
        let n = toks.len();
        let score = |i: usize| {
            if toks[i].span.is_empty() || !may_end(toks[i].span.end) {
                f32::NEG_INFINITY
            } else {
                lg[i]
            }
        };
        let mut out = Vec::new();
        let mut start = 0usize;
        for (i, tok) in toks.iter().enumerate() {
            let z = score(i);
            if z <= self.threshold
                || !(i.saturating_sub(w)..i).all(|j| score(j) < z)
                || !(i + 1..(i + w + 1).min(n)).all(|j| score(j) <= z)
            {
                continue;
            }
            let end = tok.span.end;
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

    /// Model bytes: magic, threshold, window, then the transformer.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        model_bytes(&self.bert, self.threshold, self.window)
    }

    /// [`to_bytes`](Self::to_bytes) with 8-bit weights (see [`Bert::to_bytes_q8`]).
    #[must_use]
    pub fn to_bytes_q8(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        out.extend_from_slice(&self.threshold.to_le_bytes());
        out.extend_from_slice(&self.window.to_le_bytes());
        out.extend_from_slice(&self.bert.to_bytes_q8());
        out
    }

    /// Wraps a one-logit transformer already fine-tuned for sentence ends
    /// (for example imported with a trained `classifier` head).
    ///
    /// # Errors
    ///
    /// Returns an error when `bert` does not have exactly one head logit.
    pub fn from_bert(bert: Bert, threshold: f32, window: u32) -> Result<Self> {
        if bert.config().labels != 1 {
            return Err(Error::InvalidInput(
                "sentence transformer: needs one head logit".into(),
            ));
        }
        Ok(Self {
            bert,
            threshold,
            window,
        })
    }

    /// The fine-tuned transformer (to resume training from a checkpoint).
    #[must_use]
    pub fn into_bert(self) -> Bert {
        self.bert
    }

    /// True when `bytes` starts like a [`SentenceBert`] model.
    #[must_use]
    pub fn is_model(bytes: &[u8]) -> bool {
        bytes.starts_with(MAGIC)
    }

    /// Parses [`to_bytes`](Self::to_bytes) output.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] for a truncated or foreign file.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let bad = |m: &str| Error::InvalidInput(format!("sentence transformer: {m}"));
        if !Self::is_model(bytes) {
            return Err(bad("bad magic"));
        }
        let word = |at: usize| {
            bytes
                .get(at..at + 4)
                .and_then(|s| s.try_into().ok())
                .ok_or_else(|| bad("truncated"))
        };
        let threshold = f32::from_le_bytes(word(8)?);
        let window = u32::from_le_bytes(word(12)?);
        let rest = bytes.get(16..).unwrap_or(&[]);
        let (bert, used) = Bert::from_bytes(rest)?;
        if used != rest.len() || bert.config().labels != 1 {
            return Err(bad("not a one-logit transformer"));
        }
        Ok(Self {
            bert,
            threshold,
            window,
        })
    }

    /// Writes the model to `path`.
    ///
    /// # Errors
    /// I/O errors.
    pub fn save_to_file<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        fs::write(path, self.to_bytes()).map_err(Error::Io)
    }
}

/// [`SentenceBert`] bytes of a transformer with a threshold and window.
fn model_bytes(bert: &Bert, threshold: f32, window: u32) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    out.extend_from_slice(&threshold.to_le_bytes());
    out.extend_from_slice(&window.to_le_bytes());
    out.extend_from_slice(&bert.to_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bert::BertConfig;
    use crate::spm::Unigram;

    fn base() -> Bert {
        let p = [
            "<s>",
            "<pad>",
            "</s>",
            "<unk>",
            "\u{2581}",
            "\u{2581}ab",
            "a",
            "b",
            "c",
            ".",
        ];
        let v = Unigram::new(
            p.iter().map(|s| s.to_string()).collect(),
            vec![0.0, 0.0, 0.0, 0.0, -2.0, -1.0, -3.0, -3.0, -3.0, -3.0],
            3,
        )
        .expect("vocab");
        let cfg = BertConfig {
            vocab: p.len(),
            hidden: 8,
            layers: 1,
            heads: 2,
            inter: 16,
            max_pos: 512,
            labels: 1,
        };
        Bert::random(cfg, v, 3)
    }

    #[test]
    fn labels_documents_and_paragraphs() {
        let b = base();
        // "ab c." | "ab" → tokens ▁ab ▁ c . ▁ab
        let (ids, lab) = doc_sample(&b, &["ab c. ", "ab"], 0);
        assert_eq!(ids.len(), lab.len());
        let pieces: Vec<&str> = ids
            .iter()
            .map(|&i| b.vocab().piece(i).unwrap_or("?"))
            .collect();
        assert_eq!(pieces, ["▁ab", "▁", "c", ".", "▁ab"]);
        assert_eq!(lab, [0, 0, 0, 1, IGNORE]);
        // one space between sentences: "ab c. ab"
        let (ids, lab) = doc_sample(&b, &["ab c. ", "ab"], 1);
        assert_eq!(ids.len(), 5);
        assert_eq!(lab, [0, 0, 0, 1, IGNORE]);
        // speech-like: "abc" + "ab" = "abcab", the end falls inside a token
        let (ids, lab) = doc_sample(&b, &["ab c. ", "ab"], 2);
        let pieces: Vec<&str> = ids
            .iter()
            .map(|&i| b.vocab().piece(i).unwrap_or("?"))
            .collect();
        assert_eq!(pieces.concat(), "▁abcab");
        assert_eq!(lab.iter().filter(|&&l| l == 1).count(), 1);
        // paragraphs, no whitespace: "abc." + "ab" = "abc.ab"
        let (ids, lab) = partial_sample(&b, &["ab c.", "ab"], 1);
        let pieces: Vec<&str> = ids
            .iter()
            .map(|&i| b.vocab().piece(i).unwrap_or("?"))
            .collect();
        assert_eq!(pieces, ["▁ab", "c", ".", "a", "b"]);
        assert_eq!(lab, [IGNORE, 0, 1, 0, IGNORE]);
    }

    #[test]
    fn splits_long_text_and_roundtrips() {
        let b = base();
        let mut m = SentenceBert {
            bert: b,
            threshold: 1e9,
            window: 2,
        };
        let text = "ab c. ".repeat(200);
        let (toks, lg) = m.token_logits(&text);
        assert_eq!(toks.len(), lg.len());
        assert!(lg.iter().all(|z| z.is_finite()));
        assert_eq!(m.split(&text).len(), 1);
        m.set_threshold(-1e9);
        assert!(m.split(&text).len() > 1);
        let back = SentenceBert::from_bytes(&m.to_bytes()).expect("roundtrip");
        assert_eq!(back.window(), 2);
        assert_eq!(back.split("ab c. ab"), m.split("ab c. ab"));
    }

    #[test]
    fn ends_sentences_only_at_word_ends() {
        let m = SentenceBert {
            bert: base(),
            threshold: -1e9,
            window: 0,
        };
        // every token would end a sentence; only the word end at byte 5 may
        let text = "ab c. ab";
        assert!(m.split(text).len() > 2);
        assert_eq!(m.split_at_words(text, &[5]), ["ab c.", "ab"]);
        assert_eq!(m.split_at_words(text, &[]), [text]);
        // offsets past the text are ignored
        assert_eq!(m.split_at_words(text, &[5, 99]), ["ab c.", "ab"]);
    }
}
