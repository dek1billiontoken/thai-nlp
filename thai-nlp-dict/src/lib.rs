//! Zero-dependency Thai dictionary and compact Trie engine (`std` only).

pub mod trie;

pub use trie::{PrefixMatchIter, Trie};

/// Small starter Central Thai word list (~2k words).
pub const STARTER_WORDS_TH: &str = include_str!("../data/words_th_starter.txt");

/// Full Central Thai word list (~62k words, PyThaiNLP `words_th.txt`, CC0-1.0,
/// merged with the starter list). Embedded when the `full-dict` feature is on (default).
#[cfg(feature = "full-dict")]
pub const FULL_WORDS_TH: &str = include_str!("../data/words_th_full.txt");

/// Central Thai word list used by [`default_thai_dict`]: the full list with the
/// `full-dict` feature, else the starter list.
#[cfg(feature = "full-dict")]
pub const DEFAULT_WORDS_TH: &str = FULL_WORDS_TH;
/// Central Thai word list used by [`default_thai_dict`]: the full list with the
/// `full-dict` feature, else the starter list.
#[cfg(not(feature = "full-dict"))]
pub const DEFAULT_WORDS_TH: &str = STARTER_WORDS_TH;

/// Built-in Isan (Northeastern Thai) dialect word list.
pub const WORDS_ISAN: &str = include_str!("../data/words_isan.txt");

/// Built-in Northern Thai (Kham Mueang) dialect word list.
pub const WORDS_NORTHERN: &str = include_str!("../data/words_northern.txt");

/// Built-in Southern Thai (Pak Tai) dialect word list.
pub const WORDS_SOUTHERN: &str = include_str!("../data/words_southern.txt");

/// Regional Thai dialect supported by the built-in lexicons.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dialect {
    /// Northeastern Thai (ภาษาอีสาน)
    Isan,
    /// Northern Thai / Kham Mueang (ภาษาเหนือ / คำเมือง)
    Northern,
    /// Southern Thai / Pak Tai (ภาษาใต้)
    Southern,
}

impl Dialect {
    /// All supported regional dialects.
    pub const ALL: [Self; 3] = [Self::Isan, Self::Northern, Self::Southern];

    /// Returns the embedded newline-delimited word list for this dialect.
    #[must_use]
    pub const fn word_list(self) -> &'static str {
        match self {
            Self::Isan => WORDS_ISAN,
            Self::Northern => WORDS_NORTHERN,
            Self::Southern => WORDS_SOUTHERN,
        }
    }

    /// Returns the Thai display name of this dialect.
    #[must_use]
    pub const fn thai_name(self) -> &'static str {
        match self {
            Self::Isan => "อีสาน",
            Self::Northern => "เหนือ (คำเมือง)",
            Self::Southern => "ใต้",
        }
    }
}

/// Constructs a [`Trie`] populated with the built-in Central Thai dictionary.
#[must_use]
pub fn default_thai_dict() -> Trie {
    Trie::from_str_lines(DEFAULT_WORDS_TH)
}

/// Constructs a [`Trie`] populated with Central Thai plus the specified regional dialects.
#[must_use]
pub fn thai_dict_with_dialects(dialects: &[Dialect]) -> Trie {
    let mut trie = default_thai_dict();
    for &dialect in dialects {
        for line in dialect.word_list().lines() {
            let trimmed = line.trim();
            if !trimmed.is_empty() && !trimmed.starts_with('#') {
                trie.insert(trimmed);
            }
        }
    }
    trie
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

    #[cfg(feature = "full-dict")]
    #[test]
    fn full_dict_is_default() {
        let dict = default_thai_dict();
        assert!(dict.len() > 60_000);
        assert!(dict.contains("นายกรัฐมนตรี"));
        assert!(dict.contains("ประกาศ"));
    }

    #[test]
    fn dialect_dicts_extend_base_trie() {
        let dict = thai_dict_with_dialects(&Dialect::ALL);
        assert!(dict.contains("เฮ็ดหยัง"));
        assert!(dict.contains("ลำแต้ๆ"));
        assert!(dict.contains("หรอยจังฮู้"));
    }
}
