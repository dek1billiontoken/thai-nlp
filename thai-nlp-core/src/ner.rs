//! Named-entity recognizer: a first-order structured Averaged Perceptron over
//! BIO tags with Viterbi decoding (an `I-X` tag may only follow `B-X` or `I-X`).
//!
//! Features are FNV-1a hashed into a fixed number of buckets, one weight row of
//! `n_tags` per bucket. Training is deterministic. Train on word-segmented
//! sentences, e.g. ThaiNER (`parse_ner_tsv`), with whitespace kept as tokens.

use std::fs;
use std::path::Path;

use crate::error::{Error, Result};

const MAGIC: &[u8; 8] = b"TNLPNER1";
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;
const MAX_TAGS: usize = 256;
const MAX_LOG2_BUCKETS: u32 = 26;

/// One recognized entity: label (`PERSON`, `LOCATION`, ...) and the token span
/// `start..end`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entity {
    pub label: String,
    pub start: usize,
    pub end: usize,
}

/// Entity-level scores (exact span and label match, as in `seqeval`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NerScores {
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
    pub gold: usize,
    pub predicted: usize,
    pub correct: usize,
}

/// Structured-perceptron NER tagger.
#[derive(Debug, Clone)]
pub struct NerTagger {
    tags: Vec<String>,
    log2_buckets: u32,
    /// `buckets * n_tags` emission weights.
    weights: Vec<f32>,
    /// `(n_tags + 1) * n_tags` transitions; row `n_tags` is the start state.
    trans: Vec<f32>,
    clusters: ClusterTable,
}

/// Word clusters, e.g. from `thai-embed cluster` (thai-embed-rs): one cluster
/// id per granularity for each word. Used as NER features, so words never
/// seen in the NER training data still share evidence with similar words.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ClusterTable {
    pub(crate) columns: usize,
    /// Sorted by word.
    pub(crate) rows: Vec<(String, Vec<u32>)>,
}

const MAX_CLUSTER_COLUMNS: usize = 16;
const MAX_CLUSTER_WORD: usize = 1024;

impl ClusterTable {
    /// Parses `word<TAB>id<TAB>id...` lines; a first line starting with `#`
    /// is a header. Every row must have the same number of ids.
    pub fn parse(text: &str) -> Result<Self> {
        let mut rows = Vec::new();
        let mut columns = None;
        for (n, line) in text.lines().enumerate() {
            if line.is_empty() || (n == 0 && line.starts_with('#')) {
                continue;
            }
            let mut parts = line.split('\t');
            let word = parts.next().unwrap_or("");
            let ids = parts
                .map(|p| p.trim().parse::<u32>())
                .collect::<std::result::Result<Vec<u32>, _>>()
                .map_err(|_| Error::InvalidInput(format!("clusters line {}: bad id", n + 1)))?;
            if word.is_empty() || word.len() > MAX_CLUSTER_WORD {
                continue;
            }
            if ids.is_empty()
                || ids.len() > MAX_CLUSTER_COLUMNS
                || columns.is_some_and(|c| c != ids.len())
            {
                return Err(Error::InvalidInput(format!(
                    "clusters line {}: expected the same 1..={MAX_CLUSTER_COLUMNS} ids on every line",
                    n + 1
                )));
            }
            columns = Some(ids.len());
            rows.push((word.to_string(), ids));
        }
        rows.sort();
        rows.dedup_by(|a, b| a.0 == b.0);
        Ok(ClusterTable {
            columns: columns.unwrap_or(0),
            rows,
        })
    }

    /// Number of words.
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    pub(crate) fn get(&self, word: &str) -> Option<&[u32]> {
        self.rows
            .binary_search_by(|(w, _)| w.as_str().cmp(word))
            .ok()
            .map(|i| self.rows[i].1.as_slice())
    }
}

fn fnv(ns: u8, parts: &[&str]) -> u64 {
    let mut h = FNV_OFFSET;
    h ^= u64::from(ns);
    h = h.wrapping_mul(FNV_PRIME);
    for p in parts {
        for &b in p.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(FNV_PRIME);
        }
        h ^= 0xff;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

fn shape(w: &str) -> &'static str {
    let mut thai = false;
    let mut digit = false;
    let mut latin = false;
    let mut upper = false;
    let mut space = false;
    let mut other = false;
    for c in w.chars() {
        match c {
            '\u{0E50}'..='\u{0E59}' | '0'..='9' => digit = true,
            '\u{0E00}'..='\u{0E7F}' => thai = true,
            'A'..='Z' => {
                latin = true;
                upper = true;
            }
            'a'..='z' => latin = true,
            c if c.is_whitespace() => space = true,
            _ => other = true,
        }
    }
    match (thai, digit, latin, space, other) {
        (_, _, _, true, false) if !thai && !digit && !latin => "space",
        (true, false, false, _, false) => "thai",
        (true, true, _, _, _) => "thai-digit",
        (false, true, false, _, false) => "digit",
        (false, true, _, _, true) => "digit-sym",
        (false, false, true, _, false) if upper => "latin-upper",
        (false, false, true, _, false) => "latin",
        (false, false, false, _, true) => "sym",
        _ => "mixed",
    }
}

fn prefix(w: &str, n: usize) -> &str {
    w.char_indices().nth(n).map_or(w, |(i, _)| &w[..i])
}

fn suffix(w: &str, n: usize) -> &str {
    let count = w.chars().count();
    if count <= n {
        return w;
    }
    w.char_indices().nth(count - n).map_or(w, |(i, _)| &w[i..])
}

/// Token at `i + off` or a boundary marker.
fn at<'a>(tokens: &[&'a str], i: usize, off: isize) -> &'a str {
    let j = i as isize + off;
    if j < 0 {
        "<s>"
    } else {
        tokens.get(j as usize).copied().unwrap_or("</s>")
    }
}

/// Nearest non-whitespace token before (`dir = -1`) or after (`dir = 1`) `i`.
fn near<'a>(tokens: &[&'a str], i: usize, dir: isize) -> &'a str {
    let mut j = i as isize + dir;
    while j >= 0 && (j as usize) < tokens.len() {
        let t = tokens[j as usize];
        if !t.trim().is_empty() {
            return t;
        }
        j += dir;
    }
    if dir < 0 {
        "<s>"
    } else {
        "</s>"
    }
}

fn features(tokens: &[&str], i: usize, clusters: &ClusterTable, out: &mut Vec<u64>) {
    out.clear();
    let w = tokens[i];
    let lw = w.to_lowercase();
    let p1 = at(tokens, i, -1);
    let n1 = at(tokens, i, 1);
    let np = near(tokens, i, -1);
    let nn = near(tokens, i, 1);
    let len = w.chars().count().min(8).to_string();
    out.push(fnv(0, &[]));
    out.push(fnv(1, &[&lw]));
    out.push(fnv(2, &[shape(w)]));
    out.push(fnv(3, &[prefix(&lw, 1)]));
    out.push(fnv(4, &[prefix(&lw, 2)]));
    out.push(fnv(5, &[prefix(&lw, 3)]));
    out.push(fnv(6, &[suffix(&lw, 1)]));
    out.push(fnv(7, &[suffix(&lw, 2)]));
    out.push(fnv(8, &[suffix(&lw, 3)]));
    out.push(fnv(9, &[p1]));
    out.push(fnv(10, &[n1]));
    out.push(fnv(11, &[at(tokens, i, -2)]));
    out.push(fnv(12, &[at(tokens, i, 2)]));
    out.push(fnv(13, &[p1, &lw]));
    out.push(fnv(14, &[&lw, n1]));
    out.push(fnv(15, &[np]));
    out.push(fnv(16, &[nn]));
    out.push(fnv(17, &[np, &lw]));
    out.push(fnv(18, &[&lw, nn]));
    out.push(fnv(19, &[shape(p1), shape(w), shape(n1)]));
    out.push(fnv(20, &[&len, shape(w)]));
    out.push(fnv(21, &[near(tokens, i.saturating_sub(1), -1), np]));
    out.push(fnv(22, &[nn, near(tokens, i + 1, 1)]));
    if !clusters.is_empty() {
        for (slot, word) in [(0u8, w), (1, np), (2, nn)] {
            let lower = word.to_lowercase();
            match clusters.get(&lower) {
                Some(ids) => {
                    for (k, id) in ids.iter().enumerate() {
                        let id = id.to_string();
                        let k = k.to_string();
                        out.push(fnv(40 + slot, &[&k, &id]));
                        if slot == 0 {
                            out.push(fnv(43, &[&k, &id, np]));
                            out.push(fnv(44, &[&k, &id, nn]));
                        }
                    }
                }
                None => out.push(fnv(40 + slot, &["none", shape(word)])),
            }
        }
    }
}

/// Splits a BIO tag into (prefix, label): `B-PERSON` -> (`B`, `PERSON`).
fn split_tag(tag: &str) -> (char, &str) {
    match tag.split_once('-') {
        Some((p, l)) if p == "B" || p == "I" => (p.chars().next().unwrap_or('O'), l),
        _ => ('O', ""),
    }
}

/// Entities in a BIO tag sequence; a stray `I-X` starts a new entity.
pub fn bio_entities<S: AsRef<str>>(tags: &[S]) -> Vec<Entity> {
    let mut out: Vec<Entity> = Vec::new();
    let mut open = false;
    for (i, t) in tags.iter().enumerate() {
        let (p, label) = split_tag(t.as_ref());
        let continues =
            p == 'I' && open && out.last().is_some_and(|e| e.label == label && e.end == i);
        if continues {
            if let Some(e) = out.last_mut() {
                e.end = i + 1;
            }
        } else if p == 'B' || p == 'I' {
            out.push(Entity {
                label: label.to_string(),
                start: i,
                end: i + 1,
            });
            open = true;
        } else {
            open = false;
        }
    }
    out
}

/// Entity-level precision / recall / F1 of predicted against gold tag sequences.
pub fn ner_scores<S: AsRef<str>, T: AsRef<str>>(gold: &[Vec<S>], pred: &[Vec<T>]) -> NerScores {
    let (mut g, mut p, mut c) = (0usize, 0usize, 0usize);
    for (gs, ps) in gold.iter().zip(pred) {
        let ge = bio_entities(gs);
        let pe = bio_entities(ps);
        g += ge.len();
        p += pe.len();
        c += pe.iter().filter(|e| ge.contains(e)).count();
    }
    let precision = if p == 0 { 0.0 } else { c as f64 / p as f64 };
    let recall = if g == 0 { 0.0 } else { c as f64 / g as f64 };
    let f1 = if precision + recall == 0.0 {
        0.0
    } else {
        2.0 * precision * recall / (precision + recall)
    };
    NerScores {
        precision,
        recall,
        f1,
        gold: g,
        predicted: p,
        correct: c,
    }
}

/// Reads `token<TAB>tag` lines, sentences separated by blank lines. A token
/// that is a single space may be written as an empty field.
pub fn parse_ner_tsv(text: &str) -> Result<Vec<Vec<(String, String)>>> {
    let mut out = Vec::new();
    let mut cur = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim_end_matches('\r');
        if line.is_empty() {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            continue;
        }
        let (tok, tag) = line.rsplit_once('\t').ok_or_else(|| {
            Error::InvalidInput(format!("NER TSV line {}: expected token<TAB>tag", n + 1))
        })?;
        let tok = if tok.is_empty() { " " } else { tok };
        cur.push((tok.to_string(), tag.to_string()));
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    Ok(out)
}

/// Little-endian `f32`s in `bytes` (length a multiple of 4).
fn f32s(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    (0..bytes.len() / 4).map(move |i| {
        let c = &bytes[i * 4..i * 4 + 4];
        f32::from_le_bytes([c[0], c[1], c[2], c[3]])
    })
}

impl NerTagger {
    fn n(&self) -> usize {
        self.tags.len()
    }

    fn bucket(&self, h: u64) -> usize {
        (h & ((1u64 << self.log2_buckets) - 1)) as usize
    }

    /// Whether moving from tag `a` (`None` = start) to `b` is valid BIO.
    fn allowed(&self, a: Option<usize>, b: usize) -> bool {
        let (pb, lb) = split_tag(&self.tags[b]);
        if pb != 'I' {
            return true;
        }
        match a {
            None => false,
            Some(a) => {
                let (pa, la) = split_tag(&self.tags[a]);
                (pa == 'B' || pa == 'I') && la == lb
            }
        }
    }

    fn viterbi(&self, emis: &[f32], len: usize) -> Vec<usize> {
        let n = self.n();
        if len == 0 || n == 0 {
            return Vec::new();
        }
        let neg = f32::NEG_INFINITY;
        let mut score = vec![neg; len * n];
        let mut back = vec![0usize; len * n];
        for t in 0..n {
            if self.allowed(None, t) {
                score[t] = self.trans[n * n + t] + emis[t];
            }
        }
        for i in 1..len {
            for t in 0..n {
                let mut best = neg;
                let mut arg = 0;
                for s in 0..n {
                    let prev = score[(i - 1) * n + s];
                    if prev == neg || !self.allowed(Some(s), t) {
                        continue;
                    }
                    let v = prev + self.trans[s * n + t];
                    if v > best {
                        best = v;
                        arg = s;
                    }
                }
                if best > neg {
                    score[i * n + t] = best + emis[i * n + t];
                    back[i * n + t] = arg;
                }
            }
        }
        let last = &score[(len - 1) * n..len * n];
        let mut t = (0..n)
            .max_by(|&a, &b| last[a].total_cmp(&last[b]))
            .unwrap_or(0);
        let mut path = vec![0usize; len];
        for i in (0..len).rev() {
            path[i] = t;
            t = back[i * n + t];
        }
        path
    }

    fn emissions(&self, feats: &[Vec<u64>]) -> Vec<f32> {
        let n = self.n();
        let mut emis = vec![0f32; feats.len() * n];
        for (i, fs) in feats.iter().enumerate() {
            let row = &mut emis[i * n..(i + 1) * n];
            for &h in fs {
                let b = self.bucket(h) * n;
                for (r, w) in row.iter_mut().zip(&self.weights[b..b + n]) {
                    *r += w;
                }
            }
        }
        emis
    }

    fn sentence_features(&self, tokens: &[&str]) -> Vec<Vec<u64>> {
        let mut buf = Vec::new();
        (0..tokens.len())
            .map(|i| {
                features(tokens, i, &self.clusters, &mut buf);
                buf.clone()
            })
            .collect()
    }

    /// Trains on `(token, BIO tag)` sentences for `epochs` passes, with
    /// `2^log2_buckets` feature buckets (18 is a good default).
    pub fn train(
        corpus: &[Vec<(String, String)>],
        epochs: usize,
        log2_buckets: u32,
    ) -> Result<Self> {
        Self::train_with_clusters(corpus, epochs, log2_buckets, ClusterTable::default())
    }

    /// Like [`NerTagger::train`], with word-cluster features. The clusters are
    /// stored in the model.
    pub fn train_with_clusters(
        corpus: &[Vec<(String, String)>],
        epochs: usize,
        log2_buckets: u32,
        clusters: ClusterTable,
    ) -> Result<Self> {
        if !(8..=MAX_LOG2_BUCKETS).contains(&log2_buckets) {
            return Err(Error::InvalidInput(format!(
                "log2 buckets must be 8..={MAX_LOG2_BUCKETS}"
            )));
        }
        let mut tags: Vec<String> = corpus.iter().flatten().map(|(_, t)| t.clone()).collect();
        tags.sort();
        tags.dedup();
        if tags.is_empty() || tags.len() > MAX_TAGS {
            return Err(Error::InvalidInput(format!(
                "need 1..={MAX_TAGS} distinct tags, found {}",
                tags.len()
            )));
        }
        let n = tags.len();
        let buckets = 1usize << log2_buckets;
        let mut model = NerTagger {
            tags,
            log2_buckets,
            weights: vec![0.0; buckets * n],
            trans: vec![0.0; (n + 1) * n],
            clusters,
        };
        let data: Vec<(Vec<Vec<u64>>, Vec<usize>)> = corpus
            .iter()
            .filter(|s| !s.is_empty())
            .map(|s| {
                let toks: Vec<&str> = s.iter().map(|(w, _)| w.as_str()).collect();
                let gold = s
                    .iter()
                    .map(|(_, t)| model.tags.binary_search(t).unwrap_or(0))
                    .collect();
                (model.sentence_features(&toks), gold)
            })
            .collect();

        // Averaging via accumulated (step * update) totals.
        let mut w_acc = vec![0f32; model.weights.len()];
        let mut t_acc = vec![0f32; model.trans.len()];
        let mut step = 1f32;
        let mut order: Vec<usize> = (0..data.len()).collect();
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..epochs {
            for i in (1..order.len()).rev() {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                order.swap(i, (rng % (i as u64 + 1)) as usize);
            }
            for &k in &order {
                let (feats, gold) = &data[k];
                let emis = model.emissions(feats);
                let pred = model.viterbi(&emis, feats.len());
                if pred == *gold {
                    step += 1.0;
                    continue;
                }
                for (i, fs) in feats.iter().enumerate() {
                    let (g, p) = (gold[i], pred[i]);
                    if g != p {
                        for &h in fs {
                            let b = model.bucket(h) * n;
                            model.weights[b + g] += 1.0;
                            model.weights[b + p] -= 1.0;
                            w_acc[b + g] += step;
                            w_acc[b + p] -= step;
                        }
                    }
                    let gp = if i == 0 { n } else { gold[i - 1] };
                    let pp = if i == 0 { n } else { pred[i - 1] };
                    if (gp, g) != (pp, p) {
                        model.trans[gp * n + g] += 1.0;
                        model.trans[pp * n + p] -= 1.0;
                        t_acc[gp * n + g] += step;
                        t_acc[pp * n + p] -= step;
                    }
                }
                step += 1.0;
            }
        }
        for (w, a) in model.weights.iter_mut().zip(&w_acc) {
            *w -= a / step;
        }
        for (w, a) in model.trans.iter_mut().zip(&t_acc) {
            *w -= a / step;
        }
        Ok(model)
    }

    /// BIO tag for each token.
    pub fn tag(&self, tokens: &[&str]) -> Vec<&str> {
        let feats = self.sentence_features(tokens);
        let emis = self.emissions(&feats);
        self.viterbi(&emis, tokens.len())
            .into_iter()
            .map(|t| self.tags[t].as_str())
            .collect()
    }

    /// Entities found in `tokens`.
    pub fn entities(&self, tokens: &[&str]) -> Vec<Entity> {
        bio_entities(&self.tag(tokens))
    }

    /// Entity-level scores on gold sentences.
    pub fn evaluate(&self, gold: &[Vec<(String, String)>]) -> NerScores {
        let g: Vec<Vec<&str>> = gold
            .iter()
            .map(|s| s.iter().map(|(_, t)| t.as_str()).collect())
            .collect();
        let p: Vec<Vec<&str>> = gold
            .iter()
            .map(|s| {
                let toks: Vec<&str> = s.iter().map(|(w, _)| w.as_str()).collect();
                self.tag(&toks)
            })
            .collect();
        ner_scores(&g, &p)
    }

    /// The tag set, sorted.
    pub fn tags(&self) -> &[String] {
        &self.tags
    }

    /// Sparse binary model: header, tags, transitions, non-zero emission rows.
    pub fn to_bytes(&self) -> Vec<u8> {
        let n = self.n();
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&self.log2_buckets.to_le_bytes());
        out.extend_from_slice(&(n as u32).to_le_bytes());
        for t in &self.tags {
            out.extend_from_slice(&(t.len() as u32).to_le_bytes());
            out.extend_from_slice(t.as_bytes());
        }
        for w in &self.trans {
            out.extend_from_slice(&w.to_le_bytes());
        }
        let rows: Vec<usize> = (0..self.weights.len() / n.max(1))
            .filter(|&b| self.weights[b * n..(b + 1) * n].iter().any(|&w| w != 0.0))
            .collect();
        out.extend_from_slice(&(rows.len() as u32).to_le_bytes());
        for b in rows {
            out.extend_from_slice(&(b as u32).to_le_bytes());
            for w in &self.weights[b * n..(b + 1) * n] {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        out.extend_from_slice(&(self.clusters.columns as u32).to_le_bytes());
        out.extend_from_slice(&(self.clusters.rows.len() as u32).to_le_bytes());
        for (word, ids) in &self.clusters.rows {
            out.extend_from_slice(&(word.len() as u32).to_le_bytes());
            out.extend_from_slice(word.as_bytes());
            for id in ids {
                out.extend_from_slice(&id.to_le_bytes());
            }
        }
        out
    }

    /// Parses a model; the input is untrusted and every length is checked.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let bad = |m: &str| Error::InvalidInput(format!("NER model: {m}"));
        let mut pos = 0usize;
        let mut take = |len: usize| -> Result<&[u8]> {
            let end = pos.checked_add(len).filter(|&e| e <= bytes.len());
            let end = end.ok_or_else(|| bad("truncated"))?;
            let s = &bytes[pos..end];
            pos = end;
            Ok(s)
        };
        if take(8)? != MAGIC {
            return Err(bad("bad magic"));
        }
        let u32_at = |s: &[u8]| u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
        let log2 = u32_at(take(4)?);
        if !(8..=MAX_LOG2_BUCKETS).contains(&log2) {
            return Err(bad("bucket count out of range"));
        }
        let n = u32_at(take(4)?) as usize;
        if n == 0 || n > MAX_TAGS {
            return Err(bad("tag count out of range"));
        }
        let mut tags = Vec::with_capacity(n);
        for _ in 0..n {
            let len = u32_at(take(4)?) as usize;
            if len > 256 {
                return Err(bad("tag too long"));
            }
            let s = std::str::from_utf8(take(len)?).map_err(|_| bad("tag not UTF-8"))?;
            tags.push(s.to_string());
        }
        let mut trans = Vec::with_capacity((n + 1) * n);
        trans.extend(f32s(take((n + 1) * n * 4)?));
        let buckets = 1usize << log2;
        let mut weights = vec![0f32; buckets * n];
        let rows = u32_at(take(4)?) as usize;
        if rows > buckets {
            return Err(bad("too many rows"));
        }
        for _ in 0..rows {
            let b = u32_at(take(4)?) as usize;
            if b >= buckets {
                return Err(bad("row index out of range"));
            }
            for (k, w) in f32s(take(n * 4)?).enumerate() {
                weights[b * n + k] = w;
            }
        }
        let columns = u32_at(take(4)?) as usize;
        if columns > MAX_CLUSTER_COLUMNS {
            return Err(bad("too many cluster columns"));
        }
        let count = u32_at(take(4)?) as usize;
        let mut rows: Vec<(String, Vec<u32>)> = Vec::new();
        for _ in 0..count {
            let len = u32_at(take(4)?) as usize;
            if len == 0 || len > MAX_CLUSTER_WORD {
                return Err(bad("cluster word length out of range"));
            }
            let word =
                std::str::from_utf8(take(len)?).map_err(|_| bad("cluster word not UTF-8"))?;
            let ids = take(columns * 4)?.chunks(4).map(&u32_at).collect();
            if rows.last().is_some_and(|(w, _)| w.as_str() >= word) {
                return Err(bad("cluster words not sorted"));
            }
            rows.push((word.to_string(), ids));
        }
        if take(1).is_ok() {
            return Err(bad("trailing bytes"));
        }
        Ok(NerTagger {
            tags,
            log2_buckets: log2,
            weights,
            trans,
            clusters: ClusterTable { columns, rows },
        })
    }

    pub fn save_to_file<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        fs::write(path, self.to_bytes())?;
        Ok(())
    }

    pub fn load_from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        Self::from_bytes(&fs::read(path)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sent(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs
            .iter()
            .map(|(w, t)| (w.to_string(), t.to_string()))
            .collect()
    }

    fn corpus() -> Vec<Vec<(String, String)>> {
        let mut c = Vec::new();
        for (name, place) in [
            ("สมชาย", "เชียงใหม่"),
            ("สมหญิง", "ภูเก็ต"),
            ("วิชัย", "ขอนแก่น"),
            ("มานี", "ระยอง"),
        ] {
            c.push(sent(&[
                ("นาย", "O"),
                (name, "B-PERSON"),
                (" ", "O"),
                ("ไป", "O"),
                ("จังหวัด", "B-LOCATION"),
                (place, "I-LOCATION"),
            ]));
            c.push(sent(&[
                ("คุณ", "O"),
                (name, "B-PERSON"),
                ("อยู่", "O"),
                (place, "B-LOCATION"),
            ]));
        }
        c
    }

    #[test]
    fn learns_training_data_and_generalizes_context() {
        let m = NerTagger::train(&corpus(), 10, 12).unwrap();
        let s = m.evaluate(&corpus());
        assert!(s.f1 > 0.99, "{s:?}");
        let e = m.entities(&["นาย", "ประยุทธ", " ", "ไป", "จังหวัด", "ลำปาง"]);
        assert_eq!(e[0].label, "PERSON");
        assert_eq!((e[0].start, e[0].end), (1, 2));
    }

    #[test]
    fn decoding_never_starts_with_inside_tag() {
        let m = NerTagger::train(&corpus(), 3, 12).unwrap();
        for toks in [vec!["เชียงใหม่"], vec!["จังหวัด", "x"], vec![" "]]
        {
            let tags = m.tag(&toks);
            assert!(!tags[0].starts_with("I-"), "{tags:?}");
        }
    }

    #[test]
    fn model_round_trips_and_rejects_corrupt_input() {
        let m = NerTagger::train(&corpus(), 3, 10).unwrap();
        let bytes = m.to_bytes();
        let back = NerTagger::from_bytes(&bytes).unwrap();
        let toks = ["นาย", "สมชาย", "ไป", "ระยอง"];
        assert_eq!(m.tag(&toks), back.tag(&toks));
        for cut in [0, 7, 12, 20, bytes.len() - 1] {
            assert!(NerTagger::from_bytes(&bytes[..cut]).is_err());
        }
        let mut extra = bytes.clone();
        extra.push(0);
        assert!(NerTagger::from_bytes(&extra).is_err());
    }

    #[test]
    fn cluster_features_generalize_and_round_trip() {
        let table =
            ClusterTable::parse("#k\t2\nสมชาย\t0\nสมหญิง\t0\nวิชัย\t0\nมานี\t0\nสุดา\t0\nไป\t1\n")
                .unwrap();
        assert_eq!(table.len(), 6);
        let m = NerTagger::train_with_clusters(&corpus(), 10, 12, table).unwrap();
        let back = NerTagger::from_bytes(&m.to_bytes()).unwrap();
        let toks = ["คุณ", "สุดา", "อยู่", "ระยอง"];
        assert_eq!(m.tag(&toks), back.tag(&toks));
        assert_eq!(m.tag(&toks)[1], "B-PERSON");
        assert!(ClusterTable::parse("a\t1\nb\t1\t2\n").is_err());
        assert!(ClusterTable::parse("a\tx\n").is_err());
    }

    #[test]
    fn entity_scores_match_spans_and_labels() {
        let gold = vec![vec!["B-PERSON", "I-PERSON", "O", "B-LOCATION"]];
        let pred = vec![vec!["B-PERSON", "I-PERSON", "O", "B-PERSON"]];
        let s = ner_scores(&gold, &pred);
        assert_eq!((s.gold, s.predicted, s.correct), (2, 2, 1));
        assert!((s.f1 - 0.5).abs() < 1e-9);
        let e = bio_entities(&["I-DATE", "I-DATE", "O", "B-X", "I-Y"]);
        assert_eq!(e.len(), 3);
        assert_eq!((e[0].start, e[0].end), (0, 2));
    }

    #[test]
    fn parses_tsv_with_empty_space_tokens() {
        let c = parse_ner_tsv("นาย\tO\n\tO\nสมชาย\tB-PERSON\n\nก\tO\n").unwrap();
        assert_eq!(c.len(), 2);
        assert_eq!(c[0][1].0, " ");
        assert!(parse_ner_tsv("no-tab\n").is_err());
    }
}
