//! Dictionary-based spelling check and correction suggestions.
//!
//! A word is "known" when the dictionary contains it; suggestions are
//! dictionary words within a small Levenshtein distance (see
//! [`thai_nlp_dict::Trie::fuzzy_search`]), closest first.

use thai_nlp_dict::{default_thai_dict, Trie};

use crate::normalizer::normalize;
use crate::tokenizer::Tokenizer;

/// Spelling checker over a [`Trie`] dictionary.
#[derive(Debug, Clone)]
pub struct SpellChecker {
    dict: Trie,
    max_dist: usize,
}

/// One unknown word found by [`SpellChecker::check_text`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Misspelling {
    /// The token as it appears in the normalized text.
    pub word: String,
    /// Byte offset of the token in the normalized text.
    pub offset: usize,
    /// Suggested corrections, closest first (may be empty).
    pub suggestions: Vec<String>,
}

impl Default for SpellChecker {
    fn default() -> Self {
        Self::new()
    }
}

impl SpellChecker {
    /// Checker on the built-in Central Thai dictionary, max edit distance 2.
    #[must_use]
    pub fn new() -> Self {
        Self::with_dict(default_thai_dict())
    }

    /// Checker on a custom dictionary, max edit distance 2.
    #[must_use]
    pub const fn with_dict(dict: Trie) -> Self {
        Self { dict, max_dist: 2 }
    }

    /// Sets the maximum edit distance for suggestions (clamped to 1..=3).
    #[must_use]
    pub fn max_distance(mut self, dist: usize) -> Self {
        self.max_dist = dist.clamp(1, 3);
        self
    }

    /// True when the (normalized) word is in the dictionary.
    #[must_use]
    pub fn is_known(&self, word: &str) -> bool {
        self.dict.contains(&normalize(word))
    }

    /// Up to `limit` suggestions for `word`, closest first. A known word
    /// returns itself first.
    #[must_use]
    pub fn suggest(&self, word: &str, limit: usize) -> Vec<String> {
        let word = normalize(word);
        // Short words get distance 1 only, else almost everything is "close".
        let dist = if word.chars().count() <= 3 {
            1
        } else {
            self.max_dist
        };
        let mut hits = self.dict.fuzzy_search(&word, dist);
        // Ties: a longer shared prefix first (typos cluster at word ends), then a
        // closer length.
        let len = word.chars().count();
        hits.sort_by_key(|(w, d)| {
            let shared = w
                .chars()
                .zip(word.chars())
                .take_while(|(a, b)| a == b)
                .count();
            (*d, usize::MAX - shared, w.chars().count().abs_diff(len))
        });
        hits.into_iter().take(limit).map(|(w, _)| w).collect()
    }

    /// Best correction for `word`: itself when known, else the closest
    /// suggestion, else the word unchanged.
    #[must_use]
    pub fn correct(&self, word: &str) -> String {
        if self.is_known(word) {
            return normalize(word).into_owned();
        }
        self.suggest(word, 1)
            .into_iter()
            .next()
            .unwrap_or_else(|| normalize(word).into_owned())
    }

    /// Closest distance of any dictionary word to `word`, within the limit
    /// [`suggest`](Self::suggest) uses.
    fn best_distance(&self, word: &str) -> Option<usize> {
        let dist = if word.chars().count() <= 3 {
            1
        } else {
            self.max_dist
        };
        self.dict.fuzzy_search(word, dist).first().map(|(_, d)| *d)
    }

    /// Tokenizes `text` with `tokenizer` and reports Thai tokens that are not
    /// in this checker's dictionary, with suggestions.
    ///
    /// A misspelled word often splits into a known part and an unknown rest
    /// (`โทรศัพ` → `โทร|ศัพ`), so an unknown token is also tried joined with
    /// its Thai neighbours; the span whose closest suggestion is nearest
    /// relative to its length (longer span on ties) is reported.
    #[must_use]
    pub fn check_text(&self, tokenizer: &Tokenizer, text: &str, limit: usize) -> Vec<Misspelling> {
        let normalized = normalize(text);
        let is_thai_word = |t: &str| t.chars().all(|c| matches!(c, '\u{0E01}'..='\u{0E4E}'));
        // (token, byte offset)
        let mut toks: Vec<(&str, usize)> = Vec::new();
        let mut search_from = 0usize;
        for tok in tokenizer.tokenize_normalized(&normalized, false) {
            let offset = normalized
                .get(search_from..)
                .and_then(|rest| rest.find(tok))
                .map_or(search_from, |i| search_from + i);
            search_from = offset + tok.len();
            toks.push((tok, offset));
        }
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < toks.len() {
            let Some(&(tok, offset)) = toks.get(i) else {
                break;
            };
            if !is_thai_word(tok) || self.dict.contains(tok) {
                i += 1;
                continue;
            }
            // Candidate spans [lo, hi) around i, adjacent in the text.
            let adjacent = |a: usize, b: usize| match (toks.get(a), toks.get(b)) {
                (Some(&(ta, oa)), Some(&(tb, ob))) => oa + ta.len() == ob && is_thai_word(tb),
                _ => false,
            };
            let mut spans = vec![(i, i + 1)];
            if i > 0 && adjacent(i - 1, i) && is_thai_word(toks[i - 1].0) {
                spans.push((i - 1, i + 1));
            }
            if adjacent(i, i + 1) {
                spans.push((i, i + 2));
            }
            let mut best: Option<((usize, usize), usize, usize)> = None; // span, dist, chars
            for (lo, hi) in spans {
                let (Some(&(_, start)), Some(&(last, last_off))) = (toks.get(lo), toks.get(hi - 1))
                else {
                    continue;
                };
                let Some(word) = normalized.get(start..last_off + last.len()) else {
                    continue;
                };
                if let Some(d) = self.best_distance(word) {
                    let chars = word.chars().count();
                    // Compare distance relative to length (d/chars) so a longer span
                    // with one more edit can still win; longer span on ties.
                    let better = best.is_none_or(|(_, bd, bc)| {
                        d * bc < bd * chars || (d * bc == bd * chars && chars > bc)
                    });
                    if better {
                        best = Some(((lo, hi), d, chars));
                    }
                }
            }
            let ((_, hi), word_start) = match best {
                Some((span, _, _)) => (span, toks.get(span.0).map_or(offset, |t| t.1)),
                None => ((i, i + 1), offset),
            };
            let end = toks
                .get(hi - 1)
                .map_or(offset + tok.len(), |t| t.1 + t.0.len());
            let word = normalized.get(word_start..end).unwrap_or(tok);
            out.push(Misspelling {
                word: word.to_string(),
                offset: word_start,
                suggestions: self.suggest(word, limit),
            });
            i = hi;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_words_and_suggestions() {
        let sc = SpellChecker::new();
        assert!(sc.is_known("ภาษาไทย"));
        assert!(!sc.is_known("ภาษาไทบ"));
        assert!(sc.suggest("ภาษาไทบ", 5).contains(&"ภาษาไทย".to_string()));
        assert_eq!(sc.correct("โทรศัพ"), "โทรศัพท์");
        assert_eq!(sc.correct("สวัสดี"), "สวัสดี");
    }

    #[test]
    fn check_text_joins_split_misspelling() {
        let sc = SpellChecker::new();
        let tok = Tokenizer::new();
        let found = sc.check_text(&tok, "ผมชอบโทรศัพมาก", 3);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].word, "โทรศัพ");
        assert_eq!(
            found[0].suggestions.first().map(String::as_str),
            Some("โทรศัพท์")
        );
    }

    #[test]
    fn check_text_reports_unknown_thai_tokens_only() {
        let sc = SpellChecker::with_dict(Trie::from_words(["ฉัน", "กิน", "ข้าว", "ข่าว"]));
        let tok = Tokenizer::with_dict(Trie::from_words(["ฉัน", "กิน", "ข้าว", "ข่าว"]));
        let found = sc.check_text(&tok, "ฉันกินข้าวว hello 123", 3);
        assert_eq!(found.len(), 1);
        let first = &found[0];
        assert_eq!(first.word, "ข้าวว");
        assert_eq!(first.suggestions.first().map(String::as_str), Some("ข้าว"));
        let none = sc.check_text(&tok, "ฉันกินข้าว", 3);
        assert!(none.is_empty());
    }
}
