//! Pure Rust Averaged Perceptron POS Tagger with Zero-Allocation FNV-1a Feature Hashing
//! and Zero-Dependency Binary Model Serialization (`std` only).

use std::fmt;
use std::fs;
use std::path::Path;

use crate::error::{Error, Result};

/// Total number of supported Universal Dependencies-inspired Thai POS tags.
pub const TAG_COUNT: usize = 12;

/// Default power-of-two bucket count for the feature hashing weight table (16,384 buckets).
pub const DEFAULT_BUCKETS: usize = 1 << 14;

const MODEL_MAGIC: &[u8; 4] = b"TNLP";
const MODEL_VERSION: u8 = 1;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

/// Part-of-Speech tag for Thai NLP.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum PosTag {
    /// Common noun (e.g., บ้าน, ข้าว, ภาษาไทย)
    Noun = 0,
    /// Verb (e.g., กิน, เดิน, พัฒนา)
    Verb = 1,
    /// Adjective (e.g., สวย, เร็ว, ใหม่)
    Adj = 2,
    /// Adverb (e.g., มาก, เร็วๆ, แล้ว)
    Adv = 3,
    /// Pronoun (e.g., ฉัน, เขา, เรา)
    Pron = 4,
    /// Adposition / Preposition (e.g., ที่, ใน, ของ, จาก)
    Adp = 5,
    /// Conjunction (e.g., และ, แต่, หรือ, เพราะ)
    Conj = 6,
    /// Determiner / Classifier-like modifier (e.g., นี้, นั้น, ทุก)
    Det = 7,
    /// Numeral (e.g., หนึ่ง, สอง, 1,250.50)
    Num = 8,
    /// Discourse / Final particle (e.g., ครับ, ค่ะ, นะ, ไหม)
    Part = 9,
    /// Proper noun / Named entity / URL (e.g., กรุงเทพมหานคร, Rust, https://...)
    Propn = 10,
    /// Punctuation / Symbol / Emoji
    Punct = 11,
}

impl PosTag {
    /// All POS tags ordered by their numeric index.
    pub const ALL: [Self; TAG_COUNT] = [
        Self::Noun,
        Self::Verb,
        Self::Adj,
        Self::Adv,
        Self::Pron,
        Self::Adp,
        Self::Conj,
        Self::Det,
        Self::Num,
        Self::Part,
        Self::Propn,
        Self::Punct,
    ];

    /// Returns the short uppercase tag label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Noun => "NOUN",
            Self::Verb => "VERB",
            Self::Adj => "ADJ",
            Self::Adv => "ADV",
            Self::Pron => "PRON",
            Self::Adp => "ADP",
            Self::Conj => "CONJ",
            Self::Det => "DET",
            Self::Num => "NUM",
            Self::Part => "PART",
            Self::Propn => "PROPN",
            Self::Punct => "PUNCT",
        }
    }

    /// Maps a Universal Dependencies UPOS tag to this tag set
    /// (`AUX`→VERB, `CCONJ`/`SCONJ`→CONJ, `SYM`/`X`→PUNCT, `INTJ`→PART).
    #[must_use]
    pub fn from_upos(upos: &str) -> Option<Self> {
        Some(match upos {
            "NOUN" => Self::Noun,
            "VERB" | "AUX" => Self::Verb,
            "ADJ" => Self::Adj,
            "ADV" => Self::Adv,
            "PRON" => Self::Pron,
            "ADP" => Self::Adp,
            "CCONJ" | "SCONJ" | "CONJ" => Self::Conj,
            "DET" => Self::Det,
            "NUM" => Self::Num,
            "PART" | "INTJ" => Self::Part,
            "PROPN" => Self::Propn,
            "PUNCT" | "SYM" | "X" => Self::Punct,
            _ => return None,
        })
    }

    #[inline]
    const fn index(self) -> usize {
        self as usize
    }
}

impl fmt::Display for PosTag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[inline]
fn fnv1a_extend(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

#[inline]
fn hash_feat1(namespace: u8, a: &str) -> u64 {
    let h = fnv1a_extend(FNV_OFFSET, &[namespace]);
    fnv1a_extend(h, a.as_bytes())
}

#[inline]
fn hash_feat2(namespace: u8, a: &str, b: &str) -> u64 {
    let h = fnv1a_extend(FNV_OFFSET, &[namespace]);
    let h = fnv1a_extend(h, a.as_bytes());
    let h = fnv1a_extend(h, &[0xFF]);
    fnv1a_extend(h, b.as_bytes())
}

#[inline]
fn is_number_token(tok: &str) -> bool {
    let mut has_digit = false;
    for c in tok.chars() {
        if c.is_ascii_digit() || matches!(c, '\u{0E50}'..='\u{0E59}') {
            has_digit = true;
        } else if !matches!(c, ',' | '.' | '-' | '+') {
            return false;
        }
    }
    has_digit
}

#[inline]
fn is_url_token(tok: &str) -> bool {
    tok.starts_with("http://") || tok.starts_with("https://") || tok.starts_with("www.")
}

#[inline]
fn is_latin_token(tok: &str) -> bool {
    let mut has_alpha = false;
    for c in tok.chars() {
        if c.is_ascii_alphabetic() {
            has_alpha = true;
        } else if !matches!(c, '0'..='9' | '-' | '_' | '.' | '\'') {
            return false;
        }
    }
    has_alpha
}

#[inline]
fn is_punct_or_symbol(tok: &str) -> bool {
    !tok.is_empty()
        && tok.chars().all(|c| {
            c.is_ascii_punctuation()
                || (!c.is_alphanumeric() && !matches!(c, '\u{0E00}'..='\u{0E7F}'))
        })
}

#[inline]
fn take_prefix_chars(word: &str, n: usize) -> &str {
    match word.char_indices().nth(n) {
        Some((byte_idx, _)) => word.get(..byte_idx).unwrap_or(word),
        None => word,
    }
}

#[inline]
fn take_suffix_chars(word: &str, n: usize) -> &str {
    let total = word.chars().count();
    if total <= n {
        return word;
    }
    match word.char_indices().nth(total - n) {
        Some((byte_idx, _)) => word.get(byte_idx..).unwrap_or(word),
        None => word,
    }
}

/// Fixed-size stack buffer holding hashed feature bucket indices (zero heap allocations).
struct FeatureBuf {
    buckets: [usize; 20],
    len: usize,
}

impl FeatureBuf {
    #[inline]
    const fn new() -> Self {
        Self {
            buckets: [0; 20],
            len: 0,
        }
    }

    #[inline]
    fn push(&mut self, hash: u64, mask: usize) {
        if let Some(slot) = self.buckets.get_mut(self.len) {
            *slot = (hash as usize) & mask;
            self.len += 1;
        }
    }

    #[inline]
    fn as_slice(&self) -> &[usize] {
        self.buckets.get(..self.len).unwrap_or(&[])
    }
}

/// Extracts sparse lexical, contextual, and morphological features directly into a stack buffer
/// with zero heap allocations.
fn extract_features(
    tokens: &[&str],
    i: usize,
    prev_tag: &str,
    prev2_tag: &str,
    mask: usize,
) -> FeatureBuf {
    let w = tokens.get(i).copied().unwrap_or("");
    let prev_w = if i > 0 {
        tokens.get(i - 1).copied().unwrap_or("<BOS>")
    } else {
        "<BOS>"
    };
    let prev2_w = if i > 1 {
        tokens.get(i - 2).copied().unwrap_or("<BOS2>")
    } else {
        "<BOS2>"
    };
    let next_w = tokens.get(i + 1).copied().unwrap_or("<EOS>");
    let next2_w = tokens.get(i + 2).copied().unwrap_or("<EOS2>");

    let mut buf = FeatureBuf::new();
    buf.push(hash_feat1(1, "bias"), mask);
    buf.push(hash_feat1(2, w), mask);
    buf.push(hash_feat1(3, prev_w), mask);
    buf.push(hash_feat1(4, prev2_w), mask);
    buf.push(hash_feat1(5, next_w), mask);
    buf.push(hash_feat1(6, next2_w), mask);
    buf.push(hash_feat1(7, prev_tag), mask);
    buf.push(hash_feat1(8, prev2_tag), mask);
    buf.push(hash_feat2(9, prev2_tag, prev_tag), mask);
    buf.push(hash_feat2(10, prev_tag, w), mask);

    let char_len = w.chars().count();
    if char_len >= 2 {
        buf.push(hash_feat1(11, take_prefix_chars(w, 2)), mask);
        buf.push(hash_feat1(12, take_suffix_chars(w, 2)), mask);
    }
    if char_len >= 3 {
        buf.push(hash_feat1(13, take_prefix_chars(w, 3)), mask);
        buf.push(hash_feat1(14, take_suffix_chars(w, 3)), mask);
    }

    if w.starts_with("การ") || w.starts_with("ความ") {
        buf.push(hash_feat1(15, "nominalizer"), mask);
    }
    if is_number_token(w) {
        buf.push(hash_feat1(16, "num"), mask);
    } else if is_url_token(w) {
        buf.push(hash_feat1(16, "url"), mask);
    } else if is_latin_token(w) {
        buf.push(hash_feat1(16, "latin"), mask);
    } else if is_punct_or_symbol(w) {
        buf.push(hash_feat1(16, "punct"), mask);
    }

    buf
}

/// Pure Rust Averaged Perceptron Part-of-Speech Tagger backed by a flat FNV-1a hashed weight table.
#[derive(Debug, Clone)]
pub struct PosTagger {
    weights: Vec<[f32; TAG_COUNT]>,
    mask: usize,
}

impl Default for PosTagger {
    fn default() -> Self {
        Self::new()
    }
}

impl PosTagger {
    /// Creates an untrained `PosTagger` with [`DEFAULT_BUCKETS`] feature buckets.
    #[must_use]
    pub fn new() -> Self {
        Self::with_buckets(DEFAULT_BUCKETS)
    }

    /// Creates an untrained `PosTagger` with `buckets` rounded up to a power of two (min 256).
    #[must_use]
    pub fn with_buckets(buckets: usize) -> Self {
        let size = buckets.max(256).next_power_of_two();
        Self {
            weights: vec![[0.0f32; TAG_COUNT]; size],
            mask: size - 1,
        }
    }

    /// Creates a `PosTagger` pre-trained on a built-in starter Thai annotated corpus.
    #[must_use]
    pub fn default_thai() -> Self {
        let mut tagger = Self::new();
        let corpus = built_in_training_corpus();
        tagger.train(&corpus, 8);
        tagger
    }

    #[inline]
    fn predict(&self, feat_buckets: &[usize]) -> PosTag {
        let mut scores = [0.0f32; TAG_COUNT];
        for &bucket in feat_buckets {
            if let Some(w) = self.weights.get(bucket) {
                for t in 0..TAG_COUNT {
                    scores[t] += w[t];
                }
            }
        }

        let mut best_idx = 0usize;
        let mut best_score = scores[0];
        for (idx, &score) in scores.iter().enumerate().skip(1) {
            if score > best_score {
                best_score = score;
                best_idx = idx;
            }
        }
        PosTag::ALL.get(best_idx).copied().unwrap_or(PosTag::Noun)
    }

    /// Trains the model using the Averaged Perceptron algorithm with deterministic shuffling.
    pub fn train(&mut self, corpus: &[Vec<(&str, PosTag)>], epochs: usize) {
        if corpus.is_empty() || epochs == 0 {
            return;
        }

        let bucket_count = self.weights.len();
        let mut totals = vec![[0.0f32; TAG_COUNT]; bucket_count];
        let mut timestamps = vec![[0u32; TAG_COUNT]; bucket_count];
        let mut step: u32 = 0;

        let mut indices: Vec<usize> = (0..corpus.len()).collect();
        let mut rng_state: u64 = 0x5EED_CAFE_1234_5678;

        for _ in 0..epochs {
            for i in (1..indices.len()).rev() {
                rng_state ^= rng_state << 13;
                rng_state ^= rng_state >> 7;
                rng_state ^= rng_state << 17;
                let j = (rng_state as usize) % (i + 1);
                indices.swap(i, j);
            }

            for &sent_idx in &indices {
                let sentence = match corpus.get(sent_idx) {
                    Some(s) => s,
                    None => continue,
                };
                let tokens: Vec<&str> = sentence.iter().map(|&(w, _)| w).collect();
                let mut prev_tag = "<BOS>";
                let mut prev2_tag = "<BOS2>";

                for (i, &(_, gold_tag)) in sentence.iter().enumerate() {
                    step = step.saturating_add(1);
                    let feats = extract_features(&tokens, i, prev_tag, prev2_tag, self.mask);
                    let guess = self.predict(feats.as_slice());

                    if guess != gold_tag {
                        let g_idx = gold_tag.index();
                        let p_idx = guess.index();

                        for &bucket in feats.as_slice() {
                            if let (Some(w_arr), Some(tot_arr), Some(ts_arr)) = (
                                self.weights.get_mut(bucket),
                                totals.get_mut(bucket),
                                timestamps.get_mut(bucket),
                            ) {
                                tot_arr[g_idx] +=
                                    (step.saturating_sub(ts_arr[g_idx]) as f32) * w_arr[g_idx];
                                w_arr[g_idx] += 1.0;
                                ts_arr[g_idx] = step;

                                tot_arr[p_idx] +=
                                    (step.saturating_sub(ts_arr[p_idx]) as f32) * w_arr[p_idx];
                                w_arr[p_idx] -= 1.0;
                                ts_arr[p_idx] = step;
                            }
                        }
                    }

                    prev2_tag = prev_tag;
                    prev_tag = guess.as_str();
                }
            }
        }

        if step > 0 {
            let denom = step as f32;
            for ((w_arr, tot_arr), ts_arr) in self
                .weights
                .iter_mut()
                .zip(totals.iter_mut())
                .zip(timestamps.iter())
            {
                for t in 0..TAG_COUNT {
                    tot_arr[t] += (step.saturating_sub(ts_arr[t]) as f32) * w_arr[t];
                    w_arr[t] = tot_arr[t] / denom;
                }
            }
        }
    }

    /// Tags a sequence of tokenized words and returns a parallel `Vec<PosTag>`.
    #[must_use]
    pub fn tag(&self, tokens: &[&str]) -> Vec<PosTag> {
        let mut result = Vec::with_capacity(tokens.len());
        let mut prev_tag = "<BOS>";
        let mut prev2_tag = "<BOS2>";

        for i in 0..tokens.len() {
            let tok = tokens.get(i).copied().unwrap_or("");
            let predicted = if is_number_token(tok) {
                PosTag::Num
            } else if is_url_token(tok) {
                PosTag::Propn
            } else if is_punct_or_symbol(tok) {
                PosTag::Punct
            } else {
                let feats = extract_features(tokens, i, prev_tag, prev2_tag, self.mask);
                self.predict(feats.as_slice())
            };

            result.push(predicted);
            prev2_tag = prev_tag;
            prev_tag = predicted.as_str();
        }

        result
    }

    /// Returns the number of non-zero feature buckets in the weight table.
    #[must_use]
    pub fn feature_count(&self) -> usize {
        self.weights
            .iter()
            .filter(|w| w.iter().any(|&v| v != 0.0))
            .count()
    }

    /// Serializes only non-zero weight buckets into a compact binary format (zero dependencies).
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let non_zero = self.feature_count();
        let mut out = Vec::with_capacity(14 + non_zero * (4 + TAG_COUNT * 4));
        out.extend_from_slice(MODEL_MAGIC);
        out.push(MODEL_VERSION);
        out.push(TAG_COUNT as u8);
        out.extend_from_slice(&(self.weights.len() as u32).to_le_bytes());
        out.extend_from_slice(&(non_zero as u32).to_le_bytes());

        for (idx, w) in self.weights.iter().enumerate() {
            if w.iter().any(|&v| v != 0.0) {
                out.extend_from_slice(&(idx as u32).to_le_bytes());
                for &val in w {
                    out.extend_from_slice(&val.to_le_bytes());
                }
            }
        }
        out
    }

    /// Deserializes a `PosTagger` from the compact binary format produced by [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 14 {
            return Err(Error::InvalidInput(String::from(
                "truncated POS model header",
            )));
        }
        if bytes.get(0..4) != Some(MODEL_MAGIC.as_slice()) {
            return Err(Error::InvalidInput(String::from("invalid POS model magic")));
        }
        if bytes.get(4) != Some(&MODEL_VERSION) {
            return Err(Error::InvalidInput(String::from(
                "unsupported POS model version",
            )));
        }
        if bytes.get(5) != Some(&(TAG_COUNT as u8)) {
            return Err(Error::InvalidInput(String::from(
                "incompatible POS tag count",
            )));
        }

        let buckets = read_u32_le(bytes, 6)? as usize;
        if buckets < 256 || !buckets.is_power_of_two() {
            return Err(Error::InvalidInput(String::from("invalid bucket size")));
        }
        let non_zero = read_u32_le(bytes, 10)? as usize;
        let expected_len = 14usize
            .checked_add(non_zero.saturating_mul(4 + TAG_COUNT * 4))
            .ok_or_else(|| Error::InvalidInput(String::from("model size overflow")))?;
        if bytes.len() != expected_len {
            return Err(Error::InvalidInput(String::from(
                "corrupted POS model payload",
            )));
        }

        let mut weights = vec![[0.0f32; TAG_COUNT]; buckets];
        let mut cursor = 14usize;
        for _ in 0..non_zero {
            let bucket_idx = read_u32_le(bytes, cursor)? as usize;
            cursor += 4;
            let slot = weights
                .get_mut(bucket_idx)
                .ok_or_else(|| Error::InvalidInput(String::from("bucket index out of range")))?;
            for weight in slot.iter_mut() {
                *weight = read_f32_le(bytes, cursor)?;
                cursor += 4;
            }
        }

        Ok(Self {
            weights,
            mask: buckets - 1,
        })
    }

    /// Saves the trained POS model to disk in compact binary format.
    pub fn save_to_file<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        fs::write(path, self.to_bytes())?;
        Ok(())
    }

    /// Loads a trained POS model from disk.
    pub fn load_from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let bytes = fs::read(path)?;
        Self::from_bytes(&bytes)
    }
}

/// Parses CoNLL-U text (FORM in column 2, UPOS in column 4) into tagged
/// sentences. Comment lines, multi-word token ranges (`1-2`) and empty nodes
/// (`1.1`) are skipped; a token with an unknown UPOS is an error.
///
/// # Errors
/// [`Error::InvalidInput`] naming the line of a malformed row or unknown tag.
pub fn parse_conllu(text: &str) -> Result<Vec<Vec<(String, PosTag)>>> {
    let mut sentences = Vec::new();
    let mut current = Vec::new();
    for (lineno, line) in text.lines().enumerate() {
        let line = line.trim_end_matches('\r');
        if line.trim().is_empty() {
            if !current.is_empty() {
                sentences.push(std::mem::take(&mut current));
            }
            continue;
        }
        if line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        let (Some(id), Some(form), Some(upos)) = (cols.first(), cols.get(1), cols.get(3)) else {
            return Err(Error::InvalidInput(format!(
                "CoNLL-U line {}: expected at least 4 tab-separated columns",
                lineno + 1
            )));
        };
        if id.contains('-') || id.contains('.') {
            continue;
        }
        let tag = PosTag::from_upos(upos).ok_or_else(|| {
            Error::InvalidInput(format!(
                "CoNLL-U line {}: unknown UPOS {upos:?}",
                lineno + 1
            ))
        })?;
        current.push(((*form).to_string(), tag));
    }
    if !current.is_empty() {
        sentences.push(current);
    }
    Ok(sentences)
}

impl PosTagger {
    /// Trains on owned sentences such as [`parse_conllu`] returns.
    pub fn train_owned(&mut self, corpus: &[Vec<(String, PosTag)>], epochs: usize) {
        let borrowed: Vec<Vec<(&str, PosTag)>> = corpus
            .iter()
            .map(|s| s.iter().map(|(w, t)| (w.as_str(), *t)).collect())
            .collect();
        self.train(&borrowed, epochs);
    }

    /// Token-level tagging accuracy on gold sentences: `(correct, total)`.
    #[must_use]
    pub fn accuracy(&self, gold: &[Vec<(String, PosTag)>]) -> (usize, usize) {
        let mut correct = 0usize;
        let mut total = 0usize;
        for sent in gold {
            let words: Vec<&str> = sent.iter().map(|(w, _)| w.as_str()).collect();
            let predicted = self.tag(&words);
            for ((_, want), got) in sent.iter().zip(predicted) {
                total += 1;
                if *want == got {
                    correct += 1;
                }
            }
        }
        (correct, total)
    }
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| Error::InvalidInput(String::from("unexpected EOF reading u32")))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_f32_le(bytes: &[u8], offset: usize) -> Result<f32> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| Error::InvalidInput(String::from("unexpected EOF reading f32")))?;
    Ok(f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn built_in_training_corpus() -> Vec<Vec<(&'static str, PosTag)>> {
    use PosTag::*;
    vec![
        vec![
            ("ฉัน", Pron),
            ("กิน", Verb),
            ("ข้าว", Noun),
            ("ที่", Adp),
            ("บ้าน", Noun),
        ],
        vec![
            ("เขา", Pron),
            ("อ่าน", Verb),
            ("หนังสือ", Noun),
            ("และ", Conj),
            ("เขียน", Verb),
            ("โปรแกรม", Noun),
        ],
        vec![
            ("เรา", Pron),
            ("พัฒนา", Verb),
            ("ระบบ", Noun),
            ("ภาษาไทย", Noun),
            ("ด้วย", Adp),
            ("Rust", Propn),
        ],
        vec![
            ("วันนี้", Noun),
            ("อากาศ", Noun),
            ("ดี", Adj),
            ("มาก", Adv),
            ("ครับ", Part),
        ],
        vec![
            ("เธอ", Pron),
            ("ซื้อ", Verb),
            ("กาแฟ", Noun),
            ("สอง", Num),
            ("แก้ว", Noun),
            ("ค่ะ", Part),
        ],
        vec![
            ("นักเรียน", Noun),
            ("ไป", Verb),
            ("โรงเรียน", Noun),
            ("ทุกวัน", Adv),
        ],
        vec![
            ("โปรแกรม", Noun),
            ("นี้", Det),
            ("ทำงาน", Verb),
            ("เร็ว", Adj),
            ("มาก", Adv),
        ],
        vec![
            ("การเดินทาง", Noun),
            ("ใน", Adp),
            ("กรุงเทพมหานคร", Propn),
            ("สะดวก", Adj),
            ("แล้ว", Adv),
        ],
        vec![
            ("ความเร็ว", Noun),
            ("ของ", Adp),
            ("ระบบ", Noun),
            ("ใหม่", Adj),
            ("สูง", Adj),
            ("มาก", Adv),
        ],
        vec![
            ("คุณ", Pron),
            ("ต้องการ", Verb),
            ("ทดสอบ", Verb),
            ("ข้อมูล", Noun),
            ("ไหม", Part),
        ],
        vec![
            ("แม่", Noun),
            ("ทำอาหาร", Verb),
            ("อร่อย", Adj),
            ("แต่", Conj),
            ("พ่อ", Noun),
            ("ชอบ", Verb),
            ("กิน", Verb),
            ("ผลไม้", Noun),
        ],
        vec![
            ("วิศวกร", Noun),
            ("ออกแบบ", Verb),
            ("โครงสร้าง", Noun),
            ("ข้อมูล", Noun),
            ("เพื่อ", Adp),
            ("ความเร็ว", Noun),
        ],
        vec![
            ("ราคา", Noun),
            ("สินค้า", Noun),
            ("1,250.50", Num),
            ("บาท", Noun),
            ("!", Punct),
        ],
        vec![
            ("พวก", Noun),
            ("เรา", Pron),
            ("ช่วย", Verb),
            ("กัน", Adv),
            ("ตรวจสอบ", Verb),
            ("งาน", Noun),
            ("นะ", Part),
        ],
        vec![
            ("หนังสือ", Noun),
            ("เล่ม", Noun),
            ("นั้น", Det),
            ("น่าสนใจ", Adj),
            ("หรือ", Conj),
            ("ไม่", Adv),
        ],
        vec![
            ("ฝน", Noun),
            ("ตก", Verb),
            ("หนัก", Adv),
            ("เพราะ", Conj),
            ("พายุ", Noun),
            ("เข้า", Verb),
        ],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_tokens_return_empty_tags() {
        let tagger = PosTagger::default_thai();
        assert!(tagger.tag(&[]).is_empty());
    }

    #[test]
    fn tags_thai_sentence_and_oov_classes_accurately() {
        let tagger = PosTagger::default_thai();
        assert!(tagger.feature_count() > 50);

        let tokens = ["ฉัน", "กิน", "ข้าว", "ที่", "บ้าน", "ครับ"];
        let tags = tagger.tag(&tokens);
        assert_eq!(
            tags,
            vec![
                PosTag::Pron,
                PosTag::Verb,
                PosTag::Noun,
                PosTag::Adp,
                PosTag::Noun,
                PosTag::Part
            ]
        );

        let mixed = ["การพัฒนา", "https://rust-lang.org", "3,500", "!"];
        let mixed_tags = tagger.tag(&mixed);
        assert_eq!(mixed_tags[0], PosTag::Noun);
        assert_eq!(mixed_tags[1], PosTag::Propn);
        assert_eq!(mixed_tags[2], PosTag::Num);
        assert_eq!(mixed_tags[3], PosTag::Punct);
    }

    #[test]
    fn binary_serialization_roundtrip_preserves_predictions() {
        let tagger = PosTagger::default_thai();
        let bytes = tagger.to_bytes();
        let restored = match PosTagger::from_bytes(&bytes) {
            Ok(m) => m,
            Err(e) => panic!("roundtrip failed: {e}"),
        };

        let sample = ["เรา", "พัฒนา", "ระบบ", "ภาษาไทย", "ด้วย", "Rust"];
        assert_eq!(tagger.tag(&sample), restored.tag(&sample));
        assert!(PosTagger::from_bytes(b"BAD!").is_err());
    }

    #[test]
    fn custom_training_converges_on_new_domain() {
        let mut tagger = PosTagger::new();
        let corpus = vec![
            vec![
                ("ระบบ", PosTag::Noun),
                ("รัน", PosTag::Verb),
                ("เร็ว", PosTag::Adj),
            ],
            vec![
                ("โค้ด", PosTag::Noun),
                ("รัน", PosTag::Verb),
                ("ดี", PosTag::Adj),
            ],
        ];
        tagger.train(&corpus, 5);
        assert_eq!(
            tagger.tag(&["ระบบ", "รัน", "ดี"]),
            vec![PosTag::Noun, PosTag::Verb, PosTag::Adj]
        );
    }

    #[test]
    fn conllu_parse_train_and_score() {
        let conllu = "# sent_id = 1\n1\tฉัน\t_\tPRON\t_\t_\t0\t_\t_\t_\n2\tกิน\t_\tVERB\t_\t_\t0\t_\t_\t_\n3-4\tx\t_\t_\t_\t_\t_\t_\t_\t_\n3\tข้าว\t_\tNOUN\t_\t_\t0\t_\t_\t_\n\n1\tเขา\t_\tPRON\t_\t_\t0\t_\t_\t_\n2\tวิ่ง\t_\tVERB\t_\t_\t0\t_\t_\t_\n";
        let corpus = parse_conllu(conllu).expect("valid conllu");
        assert_eq!(corpus.len(), 2);
        assert_eq!(corpus[0].len(), 3);
        let mut tagger = PosTagger::new();
        tagger.train_owned(&corpus, 5);
        let (ok, total) = tagger.accuracy(&corpus);
        assert_eq!(total, 5);
        assert_eq!(ok, 5);
        assert!(parse_conllu("1\tก\t_\tBOGUS\n").is_err());
        assert!(parse_conllu("broken line\n").is_err());
    }
}
