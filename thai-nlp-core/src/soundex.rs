//! Thai Soundex LK82 (Vichit Lorchirachoonkul, 1982) in pure Rust.
//!
//! Encodes a Thai word into a 5-character phonetic key (1 canonical initial Thai consonant + 4 digits)
//! so Thai homophones map to the same code (e.g., `รถ`/`รด` -> `ร3000`, `ศาสตร์`/`สาส` -> `ส2000`).

use crate::normalizer::normalize;

const THANTHAKHAT: char = '\u{0E4C}'; // ์

#[inline]
const fn is_thai_consonant(c: char) -> bool {
    matches!(c, '\u{0E01}'..='\u{0E2E}')
}

#[inline]
const fn is_leading_vowel(c: char) -> bool {
    matches!(c, '\u{0E40}'..='\u{0E44}')
}

#[inline]
const fn is_thai_vowel_or_tone(c: char) -> bool {
    matches!(c, '\u{0E30}'..='\u{0E3A}' | '\u{0E47}'..='\u{0E4E}')
}

/// Maps homophonous initial Thai consonants to a canonical representative.
#[inline]
const fn canonical_initial(c: char) -> char {
    match c {
        'ข' | 'ฃ' | 'ค' | 'ฅ' | 'ฆ' => 'ค',
        'ช' | 'ฌ' => 'ช',
        'ซ' | 'ศ' | 'ษ' | 'ส' => 'ส',
        'ญ' | 'ย' => 'ย',
        'ฎ' | 'ด' => 'ด',
        'ฏ' | 'ต' => 'ต',
        'ฐ' | 'ฑ' | 'ฒ' | 'ถ' | 'ท' | 'ธ' => 'ท',
        'ณ' | 'น' => 'น',
        'ผ' | 'พ' | 'ภ' => 'พ',
        'ฝ' | 'ฟ' => 'ฟ',
        'ล' | 'ฬ' => 'ล',
        'ห' | 'ฮ' => 'ฮ',
        _ => c,
    }
}

/// Maps a Thai consonant to its LK82 phonetic digit group.
/// Returns `None` for non-coding consonants (`ห`, `ฮ`, `อ`).
#[inline]
const fn lk82_digit(c: char) -> Option<char> {
    match c {
        'ก' | 'ข' | 'ฃ' | 'ค' | 'ฅ' | 'ฆ' => Some('1'),
        'จ' | 'ฉ' | 'ช' | 'ซ' | 'ฌ' | 'ศ' | 'ษ' | 'ส' => Some('2'),
        'ฎ' | 'ฏ' | 'ฐ' | 'ฑ' | 'ฒ' | 'ด' | 'ต' | 'ถ' | 'ท' | 'ธ' => Some('3'),
        'บ' | 'ป' | 'ผ' | 'ฝ' | 'พ' | 'ฟ' | 'ภ' => Some('4'),
        'ย' | 'ญ' | 'ร' | 'ล' | 'ฬ' => Some('5'),
        'น' | 'ณ' => Some('6'),
        'ง' => Some('7'),
        'ม' => Some('8'),
        'ว' => Some('9'),
        _ => None,
    }
}

/// Computes the 5-character Thai Soundex LK82 code for `word`.
///
/// Returns an empty `String` if `word` contains no Thai consonants.
#[must_use]
pub fn lk82(word: &str) -> String {
    let normalized = normalize(word);
    let chars: Vec<char> = normalized
        .chars()
        .filter(|&c| is_thai_consonant(c) || is_leading_vowel(c) || is_thai_vowel_or_tone(c))
        .collect();

    if chars.is_empty() {
        return String::new();
    }

    // Mark silent characters silenced by thanthakhat (์):
    // - `C + ์` or `C + vowel + ์` silences `C`
    // - `C1 + ร + ์` (e.g., จันทร์, ศาสตร์) silences both `C1` and `ร`
    let mut silent = vec![false; chars.len()];
    for i in 0..chars.len() {
        if chars.get(i) == Some(&THANTHAKHAT) {
            if let Some(s) = silent.get_mut(i) {
                *s = true;
            }
            let mut back = i;
            while back > 0 {
                back -= 1;
                if let Some(s) = silent.get_mut(back) {
                    *s = true;
                }
                if let Some(&c) = chars.get(back) {
                    if is_thai_consonant(c) {
                        if c == 'ร' && back > 0 {
                            if let Some(&prev_c) = chars.get(back - 1) {
                                if matches!(prev_c, 'ท' | 'ต' | 'ษ') {
                                    if let Some(s) = silent.get_mut(back - 1) {
                                        *s = true;
                                    }
                                }
                            }
                        }
                        break;
                    }
                }
            }
        }
    }

    // Locate the first non-silent Thai consonant
    let mut first_idx = None;
    for (i, &c) in chars.iter().enumerate() {
        if silent.get(i) == Some(&false) && is_thai_consonant(c) {
            first_idx = Some(i);
            break;
        }
    }

    let mut start = match first_idx {
        Some(idx) => idx,
        None => return String::new(),
    };

    // Handle `ห` นำ (e.g., หลับ -> ล, ใหญ่ -> ญ, หนู -> น, หมู -> ม, หวี -> ว)
    if chars.get(start) == Some(&'ห') {
        if let Some(&next_c) = chars.get(start + 1) {
            if silent.get(start + 1) == Some(&false)
                && matches!(next_c, 'ง' | 'ญ' | 'น' | 'ม' | 'ย' | 'ร' | 'ล' | 'ว')
            {
                start += 1;
            }
        }
    }

    let initial = match chars.get(start) {
        Some(&c) => canonical_initial(c),
        None => return String::new(),
    };

    let mut code = String::with_capacity(8);
    code.push(initial);

    let mut last_digit: Option<char> = None;
    let mut digit_count = 0usize;

    for (i, &c) in chars.iter().enumerate().skip(start + 1) {
        if digit_count >= 4 {
            break;
        }
        if silent.get(i) == Some(&true) || !is_thai_consonant(c) {
            continue;
        }
        if let Some(d) = lk82_digit(c) {
            if last_digit != Some(d) {
                code.push(d);
                last_digit = Some(d);
                digit_count += 1;
            }
        }
    }

    while digit_count < 4 {
        code.push('0');
        digit_count += 1;
    }

    code
}

/// Returns `true` if `a` and `b` have the same non-empty LK82 Soundex code.
#[must_use]
pub fn is_similar_sound(a: &str, b: &str) -> bool {
    let code_a = lk82(a);
    !code_a.is_empty() && code_a == lk82(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_and_non_thai_return_empty() {
        assert_eq!(lk82(""), "");
        assert_eq!(lk82("Rust 123 🚀"), "");
        assert!(!is_similar_sound("", ""));
    }

    #[test]
    fn matches_classic_thai_homophones() {
        assert_eq!(lk82("รถ"), "ร3000");
        assert_eq!(lk82("รด"), "ร3000");
        assert!(is_similar_sound("รถ", "รด"));

        assert_eq!(lk82("สุข"), "ส1000");
        assert_eq!(lk82("สุก"), "ส1000");
        assert!(is_similar_sound("สุข", "สุก"));

        assert_eq!(lk82("การ"), "ก5000");
        assert_eq!(lk82("กาล"), "ก5000");
        assert!(is_similar_sound("การ", "กาล"));
    }

    #[test]
    fn handles_karan_ho_nam_and_initial_homophones() {
        assert_eq!(lk82("จันทร์"), lk82("จัน"));
        assert_eq!(lk82("ศาสตร์"), lk82("สาส"));
        assert_eq!(lk82("หลับ"), lk82("ลับ"));
        assert_eq!(lk82("ฆ่า"), lk82("ค่า"));
        assert_eq!(lk82("กษัตริย์").chars().count(), 5);
    }
}
