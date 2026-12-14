//! Thai named-entity recognition with a fine-tuned transformer ([`Bert`]):
//! a linear head tags every subword piece with a BIO label. The piece
//! probabilities (averaged over the models of an ensemble that share a
//! tokenizer) go through a BIO-constrained Viterbi search, the winning piece
//! spans become character spans, and their edges are snapped so that a span
//! never starts on a Thai combining mark or ends right before one, then
//! trimmed of what ThaiNER never annotates ([`trim_edges`]).
//!
//! Texts longer than one window are cut at [`WINDOW`] tokens (`<s>` and
//! `</s>` included); the rest is not tagged, as in the training setup.

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use crate::bert::Bert;
use crate::error::{Error, Result};
use crate::json::Json;

const MAGIC: &[u8; 8] = b"TNLPNER1";
/// Tokens per input, `<s>` and `</s>` included.
pub const WINDOW: usize = 256;
/// Log-probability floor (probabilities are clipped to `1e-9`).
const MIN_PROB: f32 = 1e-9;
/// Score of a forbidden transition or start.
const FORBIDDEN: f64 = -1e9;

/// An entity: character range (`start..end`, in `char`s) and type.
pub type NerSpan = (usize, usize, String);

/// Transformer NER tagger. See the module documentation.
#[derive(Debug, Clone)]
pub struct NerBert {
    bert: Bert,
    labels: Vec<String>,
}

/// A piece's character span (whitespace trimmed; empty for space-only
/// pieces, which are not tagged) and the label probabilities. A lone word
/// marker `▁` spans the first character of its word, as in the Hugging Face
/// tokenizer the model was trained with.
#[derive(Debug, Clone, Default)]
pub struct PieceProbs {
    /// character range of each piece
    pub spans: Vec<(usize, usize)>,
    /// `spans.len() × labels` probabilities
    pub probs: Vec<f32>,
}

/// True for the characters Python's `str.isspace` accepts.
fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Thai marks that cannot start a cluster.
fn is_nonstart(c: char) -> bool {
    matches!(c, '\u{0E31}' | '\u{0E34}'..='\u{0E3A}' | '\u{0E47}'..='\u{0E4E}' | '\u{0E33}')
}

/// Moves a character span's edges outwards until it neither starts on
/// nor ends in front of a combining mark.
#[must_use]
pub fn snap(chars: &[char], mut a: usize, mut b: usize) -> (usize, usize) {
    let n = chars.len();
    while a > 0 && a < n && is_nonstart(chars[a]) {
        a -= 1;
    }
    while b < n && b > 0 && is_nonstart(chars[b]) {
        b += 1;
    }
    (a, b)
}

/// Bracket and quote pairs whose unmatched half is trimmed off an entity.
const PAIRS: [(char, char); 5] = [('(', ')'), ('"', '"'), ('“', '”'), ('‘', '’'), ('[', ']')];

/// Words a Thai entity never starts with that the model sometimes pulls in
/// (`ในประเทศไทย` → `ประเทศไทย`); `ในหลวง` keeps its `ใน`.
const LEAD_WORDS: [&str; 2] = ["ของ", "ใน"];

/// Trims what ThaiNER never annotates off an entity's edges: whitespace, an
/// opening bracket or quote whose closing half is not in the entity (and
/// the reverse at the end), a leading dash, and a leading `ใน` / `ของ`.
/// Returns an empty span (`a == b`) when nothing is left.
#[must_use]
pub fn trim_edges(chars: &[char], mut a: usize, mut b: usize) -> (usize, usize) {
    let b0 = b.min(chars.len());
    b = b0;
    'trim: while a < b {
        let w = &chars[a..b];
        let (first, last) = (w[0], w[w.len() - 1]);
        if is_space(first) || matches!(first, '-' | '–') {
            a += 1;
            continue;
        }
        if is_space(last) {
            b -= 1;
            continue;
        }
        if PAIRS
            .iter()
            .any(|&(open, close)| first == open && !w[1..].contains(&close))
        {
            a += 1;
            continue;
        }
        if PAIRS
            .iter()
            .any(|&(open, close)| last == close && !w[..w.len() - 1].contains(&open))
        {
            b -= 1;
            continue;
        }
        for word in LEAD_WORDS {
            let k = word.chars().count();
            if w.len() > k
                && w.iter().take(k).copied().eq(word.chars())
                && !(word == "ใน" && w.iter().take(6).copied().eq("ในหลวง".chars()))
                && !is_nonstart(w[k])
            {
                a += k;
                continue 'trim;
            }
        }
        break;
    }
    (a, b.max(a))
}

/// BIO role of a label: `(is_begin, is_inside, type)`; labels without a
/// `B-` / `I-` prefix are outside.
fn role(label: &str) -> (bool, bool, &str) {
    if let Some(t) = label.strip_prefix("B-") {
        (true, false, t)
    } else if let Some(t) = label.strip_prefix("I-") {
        (false, true, t)
    } else {
        (false, false, "")
    }
}

/// Most likely BIO-consistent label sequence for log-probabilities
/// (`T × labels`, row-major): an `I-X` may only follow `B-X` or `I-X`, and
/// the first label cannot be an `I-`. Ties go to the lowest label index.
#[must_use]
pub fn viterbi(lp: &[f32], labels: &[String]) -> Vec<usize> {
    let n = labels.len();
    if n == 0 || lp.len() < n {
        return Vec::new();
    }
    let t_len = lp.len() / n;
    let roles: Vec<_> = labels.iter().map(|l| role(l)).collect();
    let allowed = |i: usize, j: usize| {
        let (_, inside, ty) = roles[j];
        !inside || (roles[i].0 || roles[i].1) && roles[i].2 == ty
    };
    let mut d: Vec<f64> = (0..n)
        .map(|j| f64::from(lp[j]) + if roles[j].1 { FORBIDDEN } else { 0.0 })
        .collect();
    let mut back = vec![0usize; t_len * n];
    let mut next = vec![0.0f64; n];
    for t in 1..t_len {
        for j in 0..n {
            let (mut best, mut arg) = (f64::NEG_INFINITY, 0usize);
            for (i, &di) in d.iter().enumerate() {
                let s = di + if allowed(i, j) { 0.0 } else { FORBIDDEN };
                if s > best {
                    best = s;
                    arg = i;
                }
            }
            back[t * n + j] = arg;
            next[j] = best + f64::from(lp[t * n + j]);
        }
        std::mem::swap(&mut d, &mut next);
    }
    let mut last = 0usize;
    for (j, &v) in d.iter().enumerate() {
        if v > d[last] {
            last = j;
        }
    }
    let mut path = vec![last];
    for t in (1..t_len).rev() {
        last = back[t * n + last];
        path.push(last);
    }
    path.reverse();
    path
}

/// Entities of `text` from piece probabilities: Viterbi over the tagged
/// pieces, spans joined from `B-` to the last following `I-`, then snapped.
#[must_use]
pub fn decode(text: &str, pieces: &PieceProbs, labels: &[String]) -> Vec<NerSpan> {
    let n = labels.len();
    let idx: Vec<usize> = (0..pieces.spans.len())
        .filter(|&i| pieces.spans[i].1 > pieces.spans[i].0)
        .collect();
    if idx.is_empty() || n == 0 {
        return Vec::new();
    }
    let mut lp = Vec::with_capacity(idx.len() * n);
    for &i in &idx {
        lp.extend(
            pieces.probs[i * n..(i + 1) * n]
                .iter()
                .map(|&p| p.clamp(MIN_PROB, 1.0).ln()),
        );
    }
    let path = viterbi(&lp, labels);
    let chars: Vec<char> = text.chars().collect();
    let mut out: Vec<(usize, usize, &str)> = Vec::new();
    let mut cur: Option<(usize, usize, &str)> = None;
    for (&i, &l) in idx.iter().zip(&path) {
        let (a, b) = pieces.spans[i];
        let (begin, inside, ty) = role(&labels[l]);
        if inside && cur.is_some() {
            if let Some(c) = cur.as_mut() {
                c.1 = b;
            }
            continue;
        }
        out.extend(cur.take());
        if begin || inside {
            cur = Some((a, b, ty));
        }
    }
    out.extend(cur);
    out.into_iter()
        .filter_map(|(a, b, t)| {
            let (a, b) = snap(&chars, a, b);
            let (a, b) = trim_edges(&chars, a, b);
            (a < b).then(|| (a, b, t.to_string()))
        })
        .collect()
}

/// Label names of a checkpoint's `config.json` (`id2label`), or `None` when
/// they are the generic `LABEL_n`.
fn config_labels(dir: &Path) -> Result<Option<Vec<String>>> {
    let conf = Json::parse(&fs::read_to_string(dir.join("config.json")).map_err(Error::Io)?)?;
    let Some(map) = conf.get("id2label").and_then(Json::as_object) else {
        return Ok(None);
    };
    let mut named: Vec<(usize, String)> = Vec::new();
    for (k, v) in map {
        let (Ok(i), Some(name)) = (k.parse::<usize>(), v.as_str()) else {
            return Ok(None);
        };
        named.push((i, name.to_string()));
    }
    named.sort();
    if named.iter().enumerate().any(|(k, (i, _))| k != *i)
        || named.iter().all(|(i, n)| *n == format!("LABEL_{i}"))
    {
        return Ok(None);
    }
    Ok(Some(named.into_iter().map(|(_, n)| n).collect()))
}

/// Label names from a JSON array of strings.
///
/// # Errors
/// [`Error::InvalidInput`] if `text` is not an array of strings.
pub fn parse_labels(text: &str) -> Result<Vec<String>> {
    Json::parse(text)?
        .as_array()
        .and_then(|a| {
            a.iter()
                .map(|v| v.as_str().map(str::to_string))
                .collect::<Option<Vec<_>>>()
        })
        .ok_or_else(|| Error::InvalidInput("labels: need a JSON array of strings".into()))
}

/// True when the safetensors file at `path` lists a tensor `name` (only the
/// JSON header is read).
fn safetensors_has(path: &Path, name: &str) -> Result<bool> {
    use std::io::Read;
    let mut f = fs::File::open(path).map_err(Error::Io)?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len).map_err(Error::Io)?;
    let len = usize::try_from(u64::from_le_bytes(len)).unwrap_or(usize::MAX);
    if len > 1 << 26 {
        return Err(Error::InvalidInput("safetensors: bad header".into()));
    }
    let mut head = vec![0u8; len];
    f.read_exact(&mut head).map_err(Error::Io)?;
    let head = String::from_utf8_lossy(&head);
    Ok(head.contains(&format!("\"{name}\"")))
}

fn softmax_rows(logits: &mut [f32], n: usize) {
    for row in logits.chunks_mut(n) {
        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for v in row.iter_mut() {
            *v = (*v - mx).exp();
            sum += *v;
        }
        for v in row.iter_mut() {
            *v /= sum;
        }
    }
}

impl NerBert {
    /// Wraps a transformer already fine-tuned for token classification.
    ///
    /// # Errors
    /// Returns an error when the head size differs from the label count.
    pub fn from_bert(bert: Bert, labels: Vec<String>) -> Result<Self> {
        if labels.is_empty() || bert.config().labels != labels.len() {
            return Err(Error::InvalidInput(format!(
                "ner transformer: head has {} logits, {} labels given",
                bert.config().labels,
                labels.len()
            )));
        }
        Ok(Self { bert, labels })
    }

    /// Imports a Hugging Face `XLMRobertaForTokenClassification` (or BERT)
    /// directory: the encoder and `classifier.weight` / `classifier.bias`.
    /// `labels` default to the checkpoint's `id2label`, which must then hold
    /// real names (not `LABEL_n`).
    ///
    /// # Errors
    /// I/O errors, an unsupported checkpoint or missing label names.
    pub fn from_hf_dir<P: AsRef<Path>>(dir: P, labels: Option<Vec<String>>) -> Result<Self> {
        let dir = dir.as_ref();
        let labels = match labels {
            Some(l) => l,
            None => config_labels(dir)?.ok_or_else(|| {
                Error::InvalidInput(
                    "ner transformer: config has no label names; pass a labels list".into(),
                )
            })?,
        };
        if !dir.join("model.safetensors").exists() {
            return Err(Error::InvalidInput(
                "checkpoint: no model.safetensors".into(),
            ));
        }
        let bert = Bert::from_hf_dir(dir, labels.len(), None, 1)?;
        // a missing trained head would silently import a random one
        if !safetensors_has(&dir.join("model.safetensors"), "classifier.weight")? {
            return Err(Error::InvalidInput(
                "ner transformer: checkpoint has no classifier.weight".into(),
            ));
        }
        Self::from_bert(bert, labels)
    }

    /// The label names, in head order.
    #[must_use]
    pub fn labels(&self) -> &[String] {
        &self.labels
    }

    /// The transformer.
    #[must_use]
    pub fn bert(&self) -> &Bert {
        &self.bert
    }

    /// The transformer, consuming the model.
    #[must_use]
    pub fn into_bert(self) -> Bert {
        self.bert
    }

    /// Per-piece label probabilities of `text`.
    #[must_use]
    pub fn piece_probs(&self, text: &str) -> PieceProbs {
        let toks = self.bert.tokenize(text);
        let w = WINDOW.min(self.bert.max_len()) - 2;
        // a trailing space leaves a lone `▁` that the reference tokenizer does not emit
        let mut toks = &toks[..toks.len().min(w)];
        while toks.last().is_some_and(|t| t.span.is_empty()) {
            toks = &toks[..toks.len() - 1];
        }
        if toks.is_empty() {
            return PieceProbs::default();
        }
        // byte → char offsets
        let mut char_at = vec![0usize; text.len() + 1];
        let mut chars = Vec::new();
        for (k, (b, c)) in text.char_indices().enumerate() {
            char_at[b..b + c.len_utf8()].fill(k);
            chars.push(c);
        }
        char_at[text.len()] = chars.len();
        let spans = toks
            .iter()
            .map(|t| {
                let (mut a, mut b) = (char_at[t.span.start], char_at[t.span.end]);
                // the reference tokenizer gives a lone `▁` the first character of its word
                if a == b && b < chars.len() {
                    b += 1;
                }
                while a < b && is_space(chars[a]) {
                    a += 1;
                }
                while b > a && is_space(chars[b - 1]) {
                    b -= 1;
                }
                (a, b)
            })
            .collect();
        let ids: Vec<u32> = toks.iter().map(|t| t.id).collect();
        let n = self.labels.len();
        let all = self.bert.logits(&self.bert.wrap(&ids));
        let mut probs: Vec<f32> = all[n..(ids.len() + 1) * n].to_vec();
        softmax_rows(&mut probs, n);
        PieceProbs { spans, probs }
    }

    /// Entities of `text` as `(start_char, end_char, type)`.
    #[must_use]
    pub fn entities(&self, text: &str) -> Vec<NerSpan> {
        decode(text, &self.piece_probs(text), &self.labels)
    }

    /// Entities of many texts, scored on all cores.
    #[must_use]
    pub fn entities_batch<S: AsRef<str> + Sync>(&self, texts: &[S]) -> Vec<Vec<NerSpan>> {
        parallel_map(texts, |t| self.entities(t.as_ref()))
    }

    /// Model bytes: magic, the labels, then the transformer.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = self.prefix();
        out.extend_from_slice(&self.bert.to_bytes());
        out
    }

    /// [`to_bytes`](Self::to_bytes) with 8-bit weights (see [`Bert::to_bytes_q8`]).
    #[must_use]
    pub fn to_bytes_q8(&self) -> Vec<u8> {
        let mut out = self.prefix();
        out.extend_from_slice(&self.bert.to_bytes_q8());
        out
    }

    fn prefix(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        out.extend_from_slice(&u32::try_from(self.labels.len()).unwrap_or(0).to_le_bytes());
        for l in &self.labels {
            let b = l.as_bytes();
            out.extend_from_slice(&u16::try_from(b.len()).unwrap_or(0).to_le_bytes());
            out.extend_from_slice(b);
        }
        out
    }

    /// True when `bytes` starts like a [`NerBert`] model.
    #[must_use]
    pub fn is_model(bytes: &[u8]) -> bool {
        bytes.starts_with(MAGIC)
    }

    /// Parses [`to_bytes`](Self::to_bytes) / [`to_bytes_q8`](Self::to_bytes_q8) output.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] for a truncated or foreign file.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let bad = |m: &str| Error::InvalidInput(format!("ner transformer: {m}"));
        if !Self::is_model(bytes) {
            return Err(bad("bad magic"));
        }
        let count = bytes
            .get(8..12)
            .and_then(|s| s.try_into().ok())
            .map(u32::from_le_bytes)
            .ok_or_else(|| bad("truncated"))? as usize;
        if !(1..=1024).contains(&count) {
            return Err(bad("bad label count"));
        }
        let mut at = 12usize;
        let mut labels = Vec::with_capacity(count);
        for _ in 0..count {
            let n = bytes
                .get(at..at + 2)
                .map(|s| u16::from_le_bytes([s[0], s[1]]) as usize)
                .ok_or_else(|| bad("truncated"))?;
            let l = bytes
                .get(at + 2..at + 2 + n)
                .and_then(|s| std::str::from_utf8(s).ok())
                .ok_or_else(|| bad("bad label"))?;
            labels.push(l.to_string());
            at += 2 + n;
        }
        let rest = bytes.get(at..).unwrap_or(&[]);
        let (bert, used) = Bert::from_bytes(rest)?;
        if used != rest.len() {
            return Err(bad("trailing bytes"));
        }
        Self::from_bert(bert, labels)
    }

    /// Writes the model to `path`.
    ///
    /// # Errors
    /// I/O errors.
    pub fn save_to_file<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        fs::write(path, self.to_bytes()).map_err(Error::Io)
    }
}

/// `f` over `items` on all cores, results in order.
pub(crate) fn parallel_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = thread::available_parallelism()
        .map_or(1, |t| t.get())
        .min(items.len())
        .max(1);
    let next = AtomicUsize::new(0);
    let mut done: Vec<(usize, R)> = thread::scope(|sc| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                sc.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        let Some(item) = items.get(k) else { break };
                        mine.push((k, f(item)));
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
    done.sort_by_key(|(k, _)| *k);
    done.into_iter().map(|(_, r)| r).collect()
}

/// Several [`NerBert`] models that share one tokenizer and label list; the
/// piece probabilities are averaged before decoding.
#[derive(Debug, Clone)]
pub struct NerEnsemble {
    models: Vec<NerBert>,
}

impl NerEnsemble {
    /// # Errors
    /// Returns an error for no models, or models with a different
    /// vocabulary or label list.
    pub fn new(models: Vec<NerBert>) -> Result<Self> {
        let Some(first) = models.first() else {
            return Err(Error::InvalidInput("ner ensemble: no models".into()));
        };
        for m in &models[1..] {
            let (a, _, ua) = first.bert.vocab().parts();
            let (b, _, ub) = m.bert.vocab().parts();
            if m.labels != first.labels || ua != ub || a != b {
                return Err(Error::InvalidInput(
                    "ner ensemble: models differ in vocabulary or labels".into(),
                ));
            }
        }
        Ok(Self { models })
    }

    /// Number of models.
    #[must_use]
    pub fn len(&self) -> usize {
        self.models.len()
    }

    /// Always false (an ensemble has at least one model).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.models.is_empty()
    }

    /// The label names.
    #[must_use]
    pub fn labels(&self) -> &[String] {
        &self.models[0].labels
    }

    /// Mean of the models' piece probabilities (each model on its own thread).
    #[must_use]
    pub fn piece_probs(&self, text: &str) -> PieceProbs {
        let mut all = if self.models.len() == 1 {
            vec![self.models[0].piece_probs(text)]
        } else {
            parallel_map(&self.models, |m| m.piece_probs(text))
        };
        let mut avg = all.remove(0);
        let k = (all.len() + 1) as f32;
        for other in &all {
            for (a, b) in avg.probs.iter_mut().zip(&other.probs) {
                *a += b;
            }
        }
        if !all.is_empty() {
            avg.probs.iter_mut().for_each(|p| *p /= k);
        }
        avg
    }

    /// Entities of `text` as `(start_char, end_char, type)`.
    #[must_use]
    pub fn entities(&self, text: &str) -> Vec<NerSpan> {
        decode(text, &self.piece_probs(text), self.labels())
    }

    /// Entities of many texts; texts are spread over the cores, each scored
    /// by the models in turn.
    #[must_use]
    pub fn entities_batch<S: AsRef<str> + Sync>(&self, texts: &[S]) -> Vec<Vec<NerSpan>> {
        parallel_map(texts, |t| {
            let t = t.as_ref();
            let mut avg = self.models[0].piece_probs(t);
            for m in &self.models[1..] {
                for (a, b) in avg.probs.iter_mut().zip(&m.piece_probs(t).probs) {
                    *a += b;
                }
            }
            let k = self.models.len() as f32;
            if self.models.len() > 1 {
                avg.probs.iter_mut().for_each(|p| *p /= k);
            }
            decode(t, &avg, self.labels())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bert::BertConfig;
    use crate::spm::Unigram;

    fn labels() -> Vec<String> {
        ["O", "B-PER", "I-PER", "B-LOC", "I-LOC"]
            .iter()
            .map(|s| s.to_string())
            .collect()
    }

    /// One-hot-ish rows: probability `p` on the given label, the rest shared.
    fn rows(tags: &[usize], p: f32) -> Vec<f32> {
        let n = 5;
        let mut out = Vec::new();
        for &t in tags {
            for j in 0..n {
                out.push(if j == t {
                    p
                } else {
                    (1.0 - p) / (n - 1) as f32
                });
            }
        }
        out
    }

    fn lp(tags: &[usize], p: f32) -> Vec<f32> {
        rows(tags, p).iter().map(|v| v.ln()).collect()
    }

    #[test]
    fn viterbi_follows_clear_tags() {
        let l = labels();
        assert_eq!(viterbi(&lp(&[0, 1, 2, 0, 3], 0.9), &l), [0, 1, 2, 0, 3]);
    }

    #[test]
    fn viterbi_never_starts_inside_or_switches_type() {
        let l = labels();
        // I-PER first: must become B-PER or O
        let path = viterbi(&lp(&[2, 2], 0.6), &l);
        assert!(!l[path[0]].starts_with("I-"));
        // I-PER after B-LOC (only weakly): never emitted
        let mut m = lp(&[3, 2, 0], 0.55);
        m[5 + 2] = 0.9f32.ln();
        let path = viterbi(&m, &l);
        for w in path.windows(2) {
            if let Some(t) = l[w[1]].strip_prefix("I-") {
                assert!(l[w[0]].ends_with(t) && l[w[0]] != "O");
            }
        }
        // an I- after O is repaired, not kept
        let path = viterbi(&lp(&[0, 2, 0], 0.8), &l);
        assert_ne!(path, [0, 2, 0]);
    }

    #[test]
    fn viterbi_prefers_the_better_whole_path() {
        let l = labels();
        // middle piece: I-PER 0.4 vs O 0.5; the neighbours are PER, so the
        // joint score of B I I wins over B O I (impossible) and B O O
        let mut m = lp(&[1, 2, 2], 0.8);
        m[5] = 0.5f32.ln(); // O
        m[5 + 2] = 0.4f32.ln(); // I-PER
        assert_eq!(viterbi(&m, &l), [1, 2, 2]);
        assert!(viterbi(&[], &l).is_empty());
    }

    fn pieces(spans: &[(usize, usize)], tags: &[usize]) -> PieceProbs {
        PieceProbs {
            spans: spans.to_vec(),
            probs: rows(tags, 0.9),
        }
    }

    #[test]
    fn decode_joins_pieces_and_skips_empty_ones() {
        let l = labels();
        // "abcdefghij": specials/empty pieces carry no probability use
        let p = pieces(
            &[(0, 0), (0, 2), (2, 4), (4, 4), (5, 7), (8, 10)],
            &[0, 1, 2, 0, 3, 0],
        );
        assert_eq!(
            decode("abcdefghij", &p, &l),
            [(0, 4, "PER".to_string()), (5, 7, "LOC".to_string())]
        );
        assert!(decode("", &PieceProbs::default(), &l).is_empty());
    }

    #[test]
    fn decode_adjacent_entities_stay_separate() {
        let l = labels();
        let p = pieces(&[(0, 2), (2, 4), (4, 6)], &[1, 3, 4]);
        assert_eq!(
            decode("abcdef", &p, &l),
            [(0, 2, "PER".to_string()), (2, 6, "LOC".to_string())]
        );
    }

    #[test]
    fn trim_edges_drops_what_thainer_never_annotates() {
        let t = |s: &str| -> String {
            let c: Vec<char> = s.chars().collect();
            let (a, b) = trim_edges(&c, 0, c.len());
            c[a..b].iter().collect()
        };
        assert_eq!(t("(20 ส.ค. 61"), "20 ส.ค. 61");
        assert_eq!(t("-16 ม.ค."), "16 ม.ค.");
        assert_eq!(t("ในประเทศไทย"), "ประเทศไทย");
        assert_eq!(t("ของการรถไฟแห่งประเทศไทย"), "การรถไฟแห่งประเทศไทย");
        assert_eq!(t("สำนักงาน (องค์การมหาชน)"), "สำนักงาน (องค์การมหาชน)");
        assert_eq!(t("ทีดีอาร์ไอ)"), "ทีดีอาร์ไอ");
        assert_eq!(t("“สยาม”"), "“สยาม”");
        assert_eq!(t("สยาม”"), "สยาม");
        assert_eq!(t("ในหลวง ร.10"), "ในหลวง ร.10");
        // a lead word alone, or one whose next character is a mark, stays
        assert_eq!(t("ใน"), "ใน");
        assert_eq!(t(" กทม. "), "กทม.");
        assert_eq!(t("("), "");
        let c: Vec<char> = "ab (cd".chars().collect();
        assert_eq!(trim_edges(&c, 3, 6), (4, 6));
    }

    #[test]
    fn snap_moves_edges_off_combining_marks() {
        let t: Vec<char> = "กำลังเดินทางไปที่นั่น".chars().collect();
        // starts on the vowel mark ั (index 3) → back to ล
        assert_eq!(t[3], 'ั');
        assert_eq!(snap(&t, 3, 6), (2, 6));
        // ends right before a mark → extend over it
        assert_eq!(snap(&t, 0, 3), (0, 4));
        // plain edges stay, and the ends of the text are safe
        assert_eq!(snap(&t, 0, t.len()), (0, t.len()));
        assert_eq!(snap(&t, 4, 6), (4, 6));
        let m: Vec<char> = "ที่".chars().collect();
        assert_eq!(snap(&m, 1, 2), (0, 3));
    }

    fn tiny() -> NerBert {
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
        ];
        let v = Unigram::new(
            p.iter().map(|s| s.to_string()).collect(),
            vec![0.0, 0.0, 0.0, 0.0, -2.0, -1.0, -3.0, -3.0, -3.0],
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
            labels: 5,
        };
        NerBert::from_bert(Bert::random(cfg, v, 7), labels()).expect("model")
    }

    #[test]
    fn model_roundtrip_and_ensemble() {
        let m = tiny();
        let text = "ab cab ab";
        let probs = m.piece_probs(text);
        assert_eq!(probs.probs.len(), probs.spans.len() * 5);
        for row in probs.probs.chunks(5) {
            assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        }
        let back = NerBert::from_bytes(&m.to_bytes()).expect("f32");
        assert_eq!(back.labels(), m.labels());
        assert_eq!(back.entities(text), m.entities(text));
        let q = NerBert::from_bytes(&m.to_bytes_q8()).expect("q8");
        assert_eq!(q.piece_probs(text).spans, probs.spans);
        assert!(NerBert::from_bytes(b"TNLPNER1").is_err());
        assert!(NerBert::from_bytes(&m.to_bytes()[..40]).is_err());
        // an ensemble of identical models equals the model
        let e = NerEnsemble::new(vec![m.clone(), m.clone()]).expect("ensemble");
        let (a, b) = (e.piece_probs(text), m.piece_probs(text));
        assert!(a
            .probs
            .iter()
            .zip(&b.probs)
            .all(|(x, y)| (x - y).abs() < 1e-6));
        assert_eq!(e.entities(text), m.entities(text));
        assert_eq!(
            e.entities_batch(&[text, "ab"]),
            vec![m.entities(text), m.entities("ab")]
        );
        assert!(NerEnsemble::new(Vec::new()).is_err());
    }

    #[test]
    fn spans_are_character_offsets_and_text_is_cut_at_the_window() {
        let m = tiny();
        // "ก" is 3 bytes: offsets must count characters
        let p = m.piece_probs("กab ab");
        assert!(p.spans.iter().all(|&(a, b)| b <= 6 && a <= b));
        let long = "ab ".repeat(400);
        let p = m.piece_probs(&long);
        assert_eq!(p.spans.len(), WINDOW - 2);
    }

    #[test]
    fn lone_word_marker_spans_the_first_character_and_trailing_space_is_dropped() {
        let m = tiny();
        // "c" is tokenized as `▁` + `c`; the reference tokenizer gives both (0, 1)
        assert_eq!(m.piece_probs("c").spans, [(0, 1), (0, 1)]);
        // a trailing space adds no piece
        assert_eq!(m.piece_probs("ab ").spans, [(0, 2)]);
        assert_eq!(m.piece_probs("ab ").probs.len(), 5);
        assert!(m.piece_probs("  ").spans.is_empty());
    }

    #[test]
    fn parses_label_lists() {
        assert_eq!(
            parse_labels(r#"["O","B-X"]"#).expect("labels"),
            ["O", "B-X"]
        );
        assert!(parse_labels("{}").is_err());
        assert!(parse_labels("[1]").is_err());
    }
}
