//! Zero-dependency Thai stopwords lookup using `include_str!` + sorted slice binary search.

/// Embedded Thai stopwords list loaded at compile time via `include_str!`.
pub const RAW_STOPWORDS_TH: &str = include_str!("../data/stopwords_th.txt");

/// Compact, sorted-slice stopword set with O(log m) binary search lookup.
#[derive(Debug, Clone)]
pub struct Stopwords<'a> {
    sorted_words: Vec<&'a str>,
}

impl Default for Stopwords<'static> {
    fn default() -> Self {
        Self::default_thai()
    }
}

impl<'a> Stopwords<'a> {
    /// Builds the default Thai stopword set from the embedded `include_str!` data.
    #[must_use]
    pub fn default_thai() -> Stopwords<'static> {
        Stopwords::from_str_lines(RAW_STOPWORDS_TH)
    }

    /// Builds a sorted stopword set from newline-delimited text (ignoring blanks and `#` comments).
    #[must_use]
    pub fn from_str_lines(content: &'a str) -> Self {
        let mut sorted_words: Vec<&'a str> = content
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty() && !line.starts_with('#'))
            .collect();
        sorted_words.sort_unstable();
        sorted_words.dedup();
        Self { sorted_words }
    }

    /// Returns `true` if `word` is a stopword using O(log m) binary search.
    #[must_use]
    pub fn contains(&self, word: &str) -> bool {
        self.sorted_words.binary_search(&word).is_ok()
    }

    /// Filters stopwords out of an iterator of token slices, preserving order.
    #[must_use]
    pub fn filter<'t, I>(&self, tokens: I) -> Vec<&'t str>
    where
        I: IntoIterator<Item = &'t str>,
    {
        tokens
            .into_iter()
            .filter(|tok| !self.contains(tok))
            .collect()
    }

    /// Returns the underlying sorted slice of stopwords.
    #[must_use]
    pub fn as_slice(&self) -> &[&'a str] {
        &self.sorted_words
    }

    /// Returns the number of unique stopwords.
    #[must_use]
    pub fn len(&self) -> usize {
        self.sorted_words.len()
    }

    /// Returns `true` if the set is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.sorted_words.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_stopwords_are_sorted_and_searchable() {
        let sw = Stopwords::default_thai();
        assert!(sw.len() > 100);
        assert!(sw.as_slice().windows(2).all(|w| w[0] < w[1]));

        assert!(sw.contains("และ"));
        assert!(sw.contains("ที่"));
        assert!(sw.contains("ไม่"));
        assert!(!sw.contains("ภาษาไทย"));
        assert!(!sw.contains(""));
    }

    #[test]
    fn filters_stopwords_preserving_content_words() {
        let sw = Stopwords::default_thai();
        let tokens = ["ฉัน", "กิน", "ข้าว", "ที่", "บ้าน", "และ", "อ่าน", "หนังสือ"];
        let filtered = sw.filter(tokens);
        assert_eq!(filtered, vec!["กิน", "ข้าว", "บ้าน", "อ่าน", "หนังสือ"]);
    }
}
