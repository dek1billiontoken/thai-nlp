//! `newmm` Thai word tokenizer (DAG + BFS under TCC constraints) with
//! zero-regex finite state machines for non-Thai tokens (URL, English, numbers, emoji).

use std::collections::VecDeque;

use thai_nlp_dict::{default_thai_dict, thai_dict_with_dialects, Dialect, Trie};

use crate::normalizer::normalize;
use crate::tcc::tcc_iter;

#[inline]
const fn is_thai_char(c: char) -> bool {
    matches!(c, '\u{0E00}'..='\u{0E7F}')
}

#[inline]
const fn is_thai_digit(c: char) -> bool {
    matches!(c, '\u{0E50}'..='\u{0E59}')
}

#[inline]
const fn is_digit_char(c: char) -> bool {
    c.is_ascii_digit() || is_thai_digit(c)
}

#[inline]
const fn is_url_char(c: char) -> bool {
    c.is_ascii_alphanumeric()
        || matches!(
            c,
            '-' | '_'
                | '.'
                | '~'
                | ':'
                | '/'
                | '?'
                | '#'
                | '['
                | ']'
                | '@'
                | '!'
                | '$'
                | '&'
                | '\''
                | '('
                | ')'
                | '*'
                | '+'
                | ','
                | ';'
                | '='
                | '%'
        )
}

/// Scans a non-Thai token starting at byte 0 of `rest` using a deterministic FSM.
///
/// Returns `Some(byte_len)` if `rest` starts with whitespace, a URL, a number,
/// an ASCII/Latin word, or a non-Thai symbol/emoji; returns `None` for Thai letters.
fn scan_non_thai_token(rest: &str) -> Option<usize> {
    let first = rest.chars().next()?;

    // 1. Whitespace run
    if first.is_whitespace() {
        let mut end = 0usize;
        for (idx, ch) in rest.char_indices() {
            if ch.is_whitespace() {
                end = idx + ch.len_utf8();
            } else {
                break;
            }
        }
        return Some(end);
    }

    // 2. URL (http://, https://, www.)
    if rest.starts_with("http://") || rest.starts_with("https://") || rest.starts_with("www.") {
        let mut end = 0usize;
        for (idx, ch) in rest.char_indices() {
            if is_url_char(ch) {
                end = idx + ch.len_utf8();
            } else {
                break;
            }
        }
        while let Some(slice) = rest.get(..end) {
            if let Some(last) = slice.chars().next_back() {
                if matches!(last, '.' | ',' | ';' | ')' | '!' | '?') {
                    end -= last.len_utf8();
                    continue;
                }
            }
            break;
        }
        if end > 0 {
            return Some(end);
        }
    }

    // 3. Numbers (ASCII or Thai digits with internal `,` or `.`)
    if is_digit_char(first) {
        let mut end = 0usize;
        let mut iter = rest.char_indices().peekable();
        while let Some((idx, ch)) = iter.next() {
            if is_digit_char(ch) {
                end = idx + ch.len_utf8();
            } else if matches!(ch, '.' | ',') {
                if let Some(&(_, next_ch)) = iter.peek() {
                    if is_digit_char(next_ch) {
                        end = idx + ch.len_utf8();
                        continue;
                    }
                }
                break;
            } else {
                break;
            }
        }
        return Some(end);
    }

    // 4. Latin / English words (e.g., Rust, zero-dependency, v0.1.0, don't)
    if first.is_ascii_alphabetic() {
        let mut end = 0usize;
        let mut iter = rest.char_indices().peekable();
        while let Some((idx, ch)) = iter.next() {
            if ch.is_ascii_alphanumeric() {
                end = idx + ch.len_utf8();
            } else if matches!(ch, '-' | '_' | '\'' | '.') {
                if let Some(&(_, next_ch)) = iter.peek() {
                    if next_ch.is_ascii_alphanumeric() {
                        end = idx + ch.len_utf8();
                        continue;
                    }
                }
                break;
            } else {
                break;
            }
        }
        return Some(end);
    }

    // 5. Thai letters are handled by the TCC + Trie DAG
    if is_thai_char(first) && !is_thai_digit(first) {
        return None;
    }

    // 6. Emoji / punctuation / other Unicode symbols: single scalar value
    Some(first.len_utf8())
}

/// Thai word tokenizer implementing the `newmm` algorithm (Dictionary + TCC + DAG/BFS).
#[derive(Debug, Clone)]
pub struct Tokenizer {
    dict: Trie,
}

impl Default for Tokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl Tokenizer {
    /// Creates a `Tokenizer` using the built-in Thai dictionary.
    #[must_use]
    pub fn new() -> Self {
        Self {
            dict: default_thai_dict(),
        }
    }

    /// Creates a `Tokenizer` loaded with Central Thai plus the selected regional dialects.
    #[must_use]
    pub fn with_dialects(dialects: &[Dialect]) -> Self {
        Self {
            dict: thai_dict_with_dialects(dialects),
        }
    }

    /// Creates a `Tokenizer` backed by a custom [`Trie`] dictionary.
    #[must_use]
    pub const fn with_dict(dict: Trie) -> Self {
        Self { dict }
    }

    /// Adds a single custom word to the dictionary.
    pub fn add_word(&mut self, word: &str) -> bool {
        self.dict.insert(word)
    }

    /// Adds multiple custom words to the dictionary.
    pub fn add_words<I, S>(&mut self, words: I)
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        for w in words {
            self.dict.insert(w.as_ref());
        }
    }

    /// Returns an immutable reference to the underlying [`Trie`].
    #[must_use]
    pub const fn dict(&self) -> &Trie {
        &self.dict
    }

    /// Returns a mutable reference to the underlying [`Trie`].
    pub fn dict_mut(&mut self) -> &mut Trie {
        &mut self.dict
    }

    /// Normalizes and tokenizes `text`, optionally keeping whitespace tokens.
    #[must_use]
    pub fn tokenize(&self, text: &str, keep_whitespace: bool) -> Vec<String> {
        let normalized = normalize(text);
        self.tokenize_normalized(normalized.as_ref(), keep_whitespace)
            .into_iter()
            .map(ToOwned::to_owned)
            .collect()
    }

    /// Zero-copy `newmm` tokenization on already-normalized `&str`.
    #[must_use]
    pub fn tokenize_normalized<'a>(&self, text: &'a str, keep_whitespace: bool) -> Vec<&'a str> {
        if text.is_empty() {
            return Vec::new();
        }

        let len = text.len();

        // Build TCC validity table indexed by UTF-8 byte offset.
        let mut valid_tcc = vec![false; len + 1];
        let mut tcc_next = vec![0usize; len + 1];
        let mut offset = 0usize;
        if let Some(slot) = valid_tcc.get_mut(0) {
            *slot = true;
        }
        for cluster in tcc_iter(text) {
            let next_offset = offset + cluster.len();
            if let Some(slot) = tcc_next.get_mut(offset) {
                *slot = next_offset;
            }
            if let Some(slot) = valid_tcc.get_mut(next_offset) {
                *slot = true;
            }
            offset = next_offset;
        }

        // Build DAG and find shortest path (fewest tokens) via BFS.
        // Sentinel `usize::MAX` means unvisited, eliminating Option<usize> + Vec<bool> overhead.
        const UNVISITED: usize = usize::MAX;
        let mut parent = vec![UNVISITED; len + 1];
        let mut queue: VecDeque<usize> = VecDeque::with_capacity(64);
        let mut candidates: Vec<usize> = Vec::with_capacity(16);

        if let Some(p) = parent.get_mut(0) {
            *p = 0;
        }
        queue.push_back(0);

        while let Some(pos) = queue.pop_front() {
            if pos == len {
                break;
            }

            let rest = match text.get(pos..) {
                Some(s) if !s.is_empty() => s,
                _ => continue,
            };

            // Fast path: non-Thai token (URL, number, English, whitespace, emoji)
            if let Some(non_thai_len) = scan_non_thai_token(rest) {
                let next_pos = pos + non_thai_len;
                if parent.get(next_pos) == Some(&UNVISITED) {
                    if let Some(p) = parent.get_mut(next_pos) {
                        *p = pos;
                    }
                    queue.push_back(next_pos);
                }
                continue;
            }

            // Reuse candidates buffer to avoid per-position heap allocation.
            candidates.clear();
            for (match_len, _) in self.dict.prefix_matches(rest) {
                let next_pos = pos + match_len;
                if valid_tcc.get(next_pos) == Some(&true) {
                    candidates.push(next_pos);
                }
            }

            if !candidates.is_empty() {
                for &next_pos in candidates.iter().rev() {
                    if parent.get(next_pos) == Some(&UNVISITED) {
                        if let Some(p) = parent.get_mut(next_pos) {
                            *p = pos;
                        }
                        queue.push_back(next_pos);
                    }
                }
            } else {
                let mut oov_end = self.advance_tcc(text, pos, &tcc_next);
                while oov_end < len {
                    let tail = match text.get(oov_end..) {
                        Some(s) => s,
                        None => break,
                    };
                    if scan_non_thai_token(tail).is_some() {
                        break;
                    }
                    // Stop only where a dictionary word starts AND the text after it can
                    // carry on (end, non-Thai, or another dictionary word); otherwise a dict
                    // word inside an unknown word (ฟ|รุ้ง|ฟริ้ง) would split it.
                    let has_dict_match = self.dict.prefix_matches(tail).any(|(m_len, _)| {
                        let after = oov_end + m_len;
                        valid_tcc.get(after) == Some(&true)
                            && self.can_resume(text, after, &valid_tcc)
                    });
                    if has_dict_match {
                        break;
                    }
                    let stepped = self.advance_tcc(text, oov_end, &tcc_next);
                    if stepped <= oov_end {
                        break;
                    }
                    oov_end = stepped;
                }

                if parent.get(oov_end) == Some(&UNVISITED) {
                    if let Some(p) = parent.get_mut(oov_end) {
                        *p = pos;
                    }
                    queue.push_back(oov_end);
                }
            }
        }

        // Backtrack shortest path from `len` to `0`.
        let mut spans: Vec<(usize, usize)> = Vec::with_capacity(len / 9 + 4);
        let mut cursor = len;
        while cursor > 0 {
            match parent.get(cursor).copied() {
                Some(prev) if prev != UNVISITED && prev < cursor => {
                    spans.push((prev, cursor));
                    cursor = prev;
                }
                _ => {
                    spans.push((0, cursor));
                    break;
                }
            }
        }
        spans.reverse();

        let mut tokens = Vec::with_capacity(spans.len());
        for (start, end) in spans {
            if let Some(tok) = text.get(start..end) {
                if keep_whitespace || !tok.chars().all(char::is_whitespace) {
                    tokens.push(tok);
                }
            }
        }
        tokens
    }

    /// True when segmentation can resume cleanly at `pos`: end of text, a non-Thai
    /// token, or a dictionary word ending on a TCC boundary.
    fn can_resume(&self, text: &str, pos: usize, valid_tcc: &[bool]) -> bool {
        let Some(rest) = text.get(pos..) else {
            return false;
        };
        if rest.is_empty() || scan_non_thai_token(rest).is_some() {
            return true;
        }
        self.dict
            .prefix_matches(rest)
            .any(|(m_len, _)| valid_tcc.get(pos + m_len) == Some(&true))
    }

    fn advance_tcc(&self, text: &str, pos: usize, tcc_next: &[usize]) -> usize {
        if let Some(&next) = tcc_next.get(pos) {
            if next > pos {
                return next;
            }
        }
        match text.get(pos..).and_then(|s| s.chars().next()) {
            Some(ch) => pos + ch.len_utf8(),
            None => text.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_and_whitespace_inputs() {
        let tok = Tokenizer::new();
        assert!(tok.tokenize("", false).is_empty());
        assert!(tok.tokenize("   \t\n", false).is_empty());
        assert_eq!(tok.tokenize("  ", true), vec!["  "]);
    }

    #[test]
    fn segments_standard_and_ambiguous_thai() {
        let tok = Tokenizer::new();
        assert_eq!(
            tok.tokenize("ฉันกินข้าวที่บ้าน", false),
            vec!["ฉัน", "กินข้าว", "ที่บ้าน"]
        );
        assert_eq!(tok.tokenize("ตากลม", false), vec!["ตากลม"]);
        assert_eq!(
            tok.tokenize("เเม่น้ำ\u{200B}ก\u{0E4D}\u{0E48}\u{0E32}", false),
            vec!["แม่น้ำ", "ก่ำ"]
        );
    }

    #[test]
    fn custom_dictionary_overrides_segmentation() {
        let mut tok = Tokenizer::new();
        tok.add_word("พายไทยเอ็นแอลพี");
        assert_eq!(
            tok.tokenize("ใช้พายไทยเอ็นแอลพีทำงาน", false),
            vec!["ใช้", "พายไทยเอ็นแอลพี", "ทำงาน"]
        );
    }

    #[test]
    fn handles_oov_words_without_splitting_tcc() {
        let tok = Tokenizer::new();
        assert_eq!(
            tok.tokenize("สวยฟรุ้งฟริ้งมาก", false),
            vec!["สวย", "ฟรุ้งฟริ้ง", "มาก"]
        );
    }

    #[test]
    fn separates_urls_english_numbers_and_emoji() {
        let tok = Tokenizer::new();
        let text = "ดูที่ https://rust-lang.org/th?v=1.63 ราคา 1,250.50 บาท 🚀 Rust-100%";
        let tokens = tok.tokenize(text, false);
        assert_eq!(
            tokens,
            vec![
                "ดู",
                "ที่",
                "https://rust-lang.org/th?v=1.63",
                "ราคา",
                "1,250.50",
                "บาท",
                "🚀",
                "Rust-100",
                "%"
            ]
        );
    }
}
