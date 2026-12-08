//! Rule-based Thai sentence segmentation (zero-copy, zero-regex).

/// Common Thai sentence-ending particles / discourse markers that signal a boundary
/// when immediately followed by whitespace.
const ENDING_PARTICLES: &[&str] = &[
    "ครับ",
    "ค่ะ",
    "คะ",
    "นะครับ",
    "นะคะ",
    "จ้า",
    "จ๊ะ",
    "แล้ว",
    "เลย",
    "เถอะ",
    "ไหม",
    "มั้ย",
    "หรือ",
    "ด้วย",
    "นะ",
];

/// Common Thai abbreviations ending with `.` that must NOT trigger a sentence split.
const ABBREVIATIONS: &[&str] = &["พ.ศ.", "ค.ศ.", "ดร.", "น.ส.", "จ.ก.", "พญ.", "ร.พ.", "อ."];

#[inline]
const fn is_sentence_punct(c: char) -> bool {
    matches!(c, '!' | '?' | '？' | '！')
}

/// Checks if the slice ending at `end` finishes with a known abbreviation or decimal number.
fn ends_with_protected_dot(text: &str, dot_end: usize) -> bool {
    let prefix = match text.get(..dot_end) {
        Some(s) => s,
        None => return false,
    };

    // Protect known Thai abbreviations (e.g., พ.ศ., ดร.)
    for abbr in ABBREVIATIONS {
        if prefix.ends_with(abbr) {
            return true;
        }
    }

    // Protect URLs containing dots (check current whitespace-delimited token)
    let token_start = prefix
        .rfind(char::is_whitespace)
        .map_or(0, |idx| idx + 1);
    if let Some(tok) = prefix.get(token_start..) {
        if tok.starts_with("http://") || tok.starts_with("https://") || tok.starts_with("www.") {
            return true;
        }
    }

    // Protect decimals (e.g., 3.14) if surrounded by digits
    let before_dot = prefix.strip_suffix('.').and_then(|s| s.chars().next_back());
    let after_dot = text.get(dot_end..).and_then(|s| s.chars().next());
    if let (Some(b), Some(a)) = (before_dot, after_dot) {
        if b.is_ascii_digit() && a.is_ascii_digit() {
            return true;
        }
    }

    false
}

/// Checks if the non-whitespace span before a space ends with a Thai sentence-ending particle.
fn ends_with_ending_particle(segment: &str) -> bool {
    let trimmed = segment.trim_end();
    ENDING_PARTICLES
        .iter()
        .any(|particle| trimmed.ends_with(particle))
}

/// Splits Thai (and mixed-language) text into zero-copy sentence slices (`&str`).
///
/// Splitting rules (zero-regex):
/// 1. Hard breaks on newlines (`\n`).
/// 2. Explicit sentence-ending punctuation (`!`, `?`, or `.` when not inside an
///    abbreviation like `พ.ศ.`/`ดร.`, decimal number, or URL).
/// 3. Double/multiple spaces, or single space immediately following a Thai
///    sentence-ending particle (e.g., `ครับ`, `ค่ะ`, `แล้ว`, `ไหม`).
#[must_use]
pub fn sent_tokenize(text: &str) -> Vec<&str> {
    if text.trim().is_empty() {
        return Vec::new();
    }

    let mut sentences: Vec<&str> = Vec::new();
    let mut start = 0usize;
    let mut chars = text.char_indices().peekable();

    while let Some((idx, ch)) = chars.next() {
        let next_idx = idx + ch.len_utf8();

        // Rule 1: Newline always ends the current sentence
        if ch == '\n' {
            if let Some(seg) = text.get(start..idx).map(str::trim) {
                if !seg.is_empty() {
                    sentences.push(seg);
                }
            }
            start = next_idx;
            continue;
        }

        // Rule 2: Explicit sentence punctuation
        if is_sentence_punct(ch) {
            // Consume repeated punctuation (e.g., "!!" or "?!")
            let mut end = next_idx;
            while let Some(&(p_idx, p_ch)) = chars.peek() {
                if is_sentence_punct(p_ch) {
                    end = p_idx + p_ch.len_utf8();
                    chars.next();
                } else {
                    break;
                }
            }
            if let Some(seg) = text.get(start..end).map(str::trim) {
                if !seg.is_empty() {
                    sentences.push(seg);
                }
            }
            start = end;
            continue;
        }

        if ch == '.' && !ends_with_protected_dot(text, next_idx) {
            // Split on `.` only if followed by whitespace or end-of-string
            let followed_by_boundary = chars
                .peek()
                .map_or(true, |&(_, next_ch)| next_ch.is_whitespace());
            if followed_by_boundary {
                if let Some(seg) = text.get(start..next_idx).map(str::trim) {
                    if !seg.is_empty() {
                        sentences.push(seg);
                    }
                }
                start = next_idx;
                continue;
            }
        }

        // Rule 3: Whitespace heuristics (multiple spaces OR ending particle + space)
        if ch == ' ' || ch == '\t' {
            let mut space_count = 1usize;
            let mut end_ws = next_idx;
            while let Some(&(w_idx, w_ch)) = chars.peek() {
                if w_ch == ' ' || w_ch == '\t' {
                    space_count += 1;
                    end_ws = w_idx + w_ch.len_utf8();
                    chars.next();
                } else {
                    break;
                }
            }

            let should_split = space_count >= 2
                || text
                    .get(start..idx)
                    .map_or(false, ends_with_ending_particle);

            if should_split {
                if let Some(seg) = text.get(start..idx).map(str::trim) {
                    if !seg.is_empty() {
                        sentences.push(seg);
                    }
                }
                start = end_ws;
            }
        }
    }

    if let Some(tail) = text.get(start..).map(str::trim) {
        if !tail.is_empty() {
            sentences.push(tail);
        }
    }

    sentences
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handles_empty_and_whitespace() {
        assert!(sent_tokenize("").is_empty());
        assert!(sent_tokenize("   \n\t  ").is_empty());
    }

    #[test]
    fn splits_on_particles_double_spaces_and_newlines() {
        let text = "สวัสดีครับ วันนี้อากาศดีมาก  พรุ่งนี้ฝนจะตกไหม\nขอบคุณค่ะ";
        assert_eq!(
            sent_tokenize(text),
            vec![
                "สวัสดีครับ",
                "วันนี้อากาศดีมาก",
                "พรุ่งนี้ฝนจะตกไหม",
                "ขอบคุณค่ะ",
            ]
        );
    }

    #[test]
    fn protects_abbreviations_decimals_and_urls() {
        let text = "ดร.สมชายเกิด พ.ศ.2530 ราคา 3.14 บาท ดู https://example.com/a.b ดีไหม? เยี่ยมมาก!";
        assert_eq!(
            sent_tokenize(text),
            vec![
                "ดร.สมชายเกิด พ.ศ.2530 ราคา 3.14 บาท ดู https://example.com/a.b ดีไหม?",
                "เยี่ยมมาก!",
            ]
        );
    }
}
