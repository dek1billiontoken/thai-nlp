//! Zero-dependency Thai dictionary and compact Trie engine (`std` only).

pub mod trie;

pub use trie::{PrefixMatchIter, Trie};

/// Built-in starter Thai word list embedded at compile time.
pub const DEFAULT_WORDS_TH: &str = include_str!("../data/words_th.txt");

/// Constructs a [`Trie`] populated with the built-in Thai dictionary.
#[must_use]
pub fn default_thai_dict() -> Trie {
    Trie::from_str_lines(DEFAULT_WORDS_TH)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_dict_loads_successfully() {
        let dict = default_thai_dict();
        assert!(dict.len() > 500);
        assert!(dict.contains("ภาษาไทย"));
        assert!(dict.contains("กรุงเทพมหานคร"));
    }
}
