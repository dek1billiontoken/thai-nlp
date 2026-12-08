//! Thai Unicode normalization with a zero-copy fast path.

use std::borrow::Cow;

const ZERO_WIDTH_SPACE: char = '\u{200B}';
const ZERO_WIDTH_NON_JOINER: char = '\u{200C}';
const ZERO_WIDTH_JOINER: char = '\u{200D}';
const BOM: char = '\u{FEFF}';

const SARA_AA: char = '\u{0E32}'; // า
const SARA_AM: char = '\u{0E33}'; // ำ
const SARA_E: char = '\u{0E40}'; // เ
const SARA_AE: char = '\u{0E41}'; // แ
const NIKHAHIT: char = '\u{0E4D}'; // ํ

#[inline]
const fn is_zero_width(c: char) -> bool {
    matches!(
        c,
        ZERO_WIDTH_SPACE | ZERO_WIDTH_NON_JOINER | ZERO_WIDTH_JOINER | BOM
    )
}

#[inline]
const fn is_below_vowel(c: char) -> bool {
    matches!(c, '\u{0E38}'..='\u{0E3A}')
}

#[inline]
const fn is_above_vowel(c: char) -> bool {
    matches!(c, '\u{0E31}' | '\u{0E34}'..='\u{0E37}' | '\u{0E47}')
}

#[inline]
const fn is_tone_or_sign(c: char) -> bool {
    matches!(c, '\u{0E48}'..='\u{0E4E}')
}

/// Fixed-size stack buffer for canonicalizing Thai combining marks
/// in order: below vowel -> above vowel -> tone/sign -> sara am / nikhahit.
#[derive(Default)]
struct CombiningCluster {
    below: Option<char>,
    above: Option<char>,
    tone: Option<char>,
    has_nikhahit: bool,
    has_sara_am: bool,
}

impl CombiningCluster {
    #[inline]
    fn is_empty(&self) -> bool {
        self.below.is_none()
            && self.above.is_none()
            && self.tone.is_none()
            && !self.has_nikhahit
            && !self.has_sara_am
    }

    fn flush_into(&mut self, out: &mut String) {
        if let Some(c) = self.below.take() {
            out.push(c);
        }
        if let Some(c) = self.above.take() {
            out.push(c);
        }
        if let Some(c) = self.tone.take() {
            out.push(c);
        }
        if self.has_sara_am {
            out.push(SARA_AM);
            self.has_sara_am = false;
        }
        if self.has_nikhahit {
            out.push(NIKHAHIT);
            self.has_nikhahit = false;
        }
    }
}

/// Returns `true` if `input` requires any normalization transformation.
fn needs_normalization(input: &str) -> bool {
    let mut prev: Option<char> = None;
    let mut seen_below = false;
    let mut seen_above = false;
    let mut seen_tone = false;
    let mut seen_nikhahit = false;

    for c in input.chars() {
        if is_zero_width(c) {
            return true;
        }
        if c == SARA_E && prev == Some(SARA_E) {
            return true;
        }
        if c == SARA_AA && seen_nikhahit {
            return true;
        }

        if is_below_vowel(c) {
            if seen_below || seen_above || seen_tone {
                return true;
            }
            seen_below = true;
        } else if is_above_vowel(c) {
            if seen_above || seen_tone {
                return true;
            }
            seen_above = true;
        } else if is_tone_or_sign(c) {
            if prev == Some(SARA_AM) || seen_tone {
                return true;
            }
            seen_tone = true;
            if c == NIKHAHIT {
                seen_nikhahit = true;
            }
        } else {
            seen_below = false;
            seen_above = false;
            seen_tone = false;
            seen_nikhahit = false;
        }

        prev = Some(c);
    }

    false
}

/// Normalizes Thai Unicode text into canonical form.
///
/// Operations performed:
/// 1. Removes zero-width characters (`\u{200B}`, `\u{200C}`, `\u{200D}`, `\u{FEFF}`).
/// 2. Converts consecutive `เ` + `เ` (`\u{0E40}\u{0E40}`) into `แ` (`\u{0E41}`).
/// 3. Composes nikhahit (`\u{0E4D}`) + sara aa (`\u{0E32}`) into sara am (`\u{0E33}`),
///    even when separated by a tone mark (e.g., `กํ่า` -> `ก่ำ`).
/// 4. Reorders Thai combining marks to canonical order:
///    below vowel -> above vowel -> tone mark -> sara am (`ำ`),
///    and deduplicates repeated combining marks in the same slot (keeping the first).
///
/// Returns [`Cow::Borrowed`] without allocating if `input` is already normalized.
#[must_use]
pub fn normalize(input: &str) -> Cow<'_, str> {
    if !needs_normalization(input) {
        return Cow::Borrowed(input);
    }

    let mut out = String::with_capacity(input.len());
    let mut cluster = CombiningCluster::default();

    for c in input.chars() {
        if is_zero_width(c) {
            continue;
        }

        if c == NIKHAHIT {
            if cluster.has_sara_am {
                cluster.flush_into(&mut out);
            }
            cluster.has_nikhahit = true;
            continue;
        }

        if c == SARA_AA && cluster.has_nikhahit {
            cluster.has_nikhahit = false;
            cluster.has_sara_am = true;
            continue;
        }

        if c == SARA_AM {
            if cluster.has_sara_am {
                cluster.flush_into(&mut out);
            }
            cluster.has_sara_am = true;
            continue;
        }

        if is_below_vowel(c) {
            if cluster.has_sara_am {
                cluster.flush_into(&mut out);
            }
            cluster.below.get_or_insert(c);
            continue;
        }

        if is_above_vowel(c) {
            if cluster.has_sara_am {
                cluster.flush_into(&mut out);
            }
            cluster.above.get_or_insert(c);
            continue;
        }

        if is_tone_or_sign(c) {
            cluster.tone.get_or_insert(c);
            continue;
        }

        if !cluster.is_empty() {
            cluster.flush_into(&mut out);
        }

        if c == SARA_E && out.ends_with(SARA_E) {
            out.pop();
            out.push(SARA_AE);
        } else {
            out.push(c);
        }
    }

    if !cluster.is_empty() {
        cluster.flush_into(&mut out);
    }

    Cow::Owned(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_and_clean_text_use_zero_copy() {
        assert!(matches!(normalize(""), Cow::Borrowed("")));
        assert!(matches!(
            normalize("สวัสดีครับ ก่ำ กิ่ กุ่"),
            Cow::Borrowed("สวัสดีครับ ก่ำ กิ่ กุ่")
        ));
    }

    #[test]
    fn converts_double_sara_e_to_sara_ae() {
        assert_eq!(normalize("เเม่น้ำ"), "แม่น้ำ");
        assert_eq!(normalize("เ\u{200B}เม่"), "แม่");
        assert_eq!(normalize("เเเ"), "แเ");
    }

    #[test]
    fn composes_nikhahit_and_sara_aa_to_sara_am() {
        assert_eq!(normalize("ก\u{0E4D}\u{0E32}"), "กำ");
        assert_eq!(normalize("ก\u{0E4D}\u{0E48}\u{0E32}"), "ก่ำ");
        assert_eq!(normalize("ก\u{0E48}\u{0E4D}\u{0E32}"), "ก่ำ");
        assert_eq!(normalize("ก\u{0E33}\u{0E48}"), "ก่ำ");
    }

    #[test]
    fn reorders_vowels_and_tone_marks() {
        assert_eq!(normalize("ก\u{0E48}\u{0E34}"), "กิ่");
        assert_eq!(normalize("ก\u{0E49}\u{0E38}"), "กุ้");
        assert_eq!(normalize("ก\u{0E48}\u{0E31}"), "กั่");
    }

    #[test]
    fn deduplicates_repeated_tones_and_vowels() {
        assert_eq!(normalize("ก\u{0E48}\u{0E48}"), "ก่");
        assert_eq!(normalize("ก\u{0E34}\u{0E34}\u{0E48}\u{0E49}"), "กิ่");
    }

    #[test]
    fn strips_zero_width_characters() {
        assert_eq!(
            normalize("\u{FEFF}ภาษา\u{200B}ไทย\u{200C}บริสุทธิ์\u{200D}"),
            "ภาษาไทยบริสุทธิ์"
        );
    }

    #[test]
    fn preserves_emoji_urls_and_english_mixed_with_thai() {
        let raw = "อ่านข่าวที่ https://example.com/th?a=1&b=2 🚀 เเบบ\u{200B}เร็ว";
        let expected = "อ่านข่าวที่ https://example.com/th?a=1&b=2 🚀 แบบเร็ว";
        assert_eq!(normalize(raw), expected);

        let clean = "Rust 100% 🦀 https://rust-lang.org";
        assert!(matches!(normalize(clean), Cow::Borrowed(_)));
    }
}
