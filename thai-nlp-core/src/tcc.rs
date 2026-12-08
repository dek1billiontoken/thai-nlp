//! Thai Character Cluster (TCC) state machine (zero-copy, zero-dependency).
//!
//! TCC groups Thai characters into indivisible units that must not be split
//! during word segmentation (e.g., `เกาะ`, `เสือ`, `เป็ด`, `กัน`, `ก่ำ`).

/// Maximum number of Unicode scalar values inspected in a single TCC lookahead.
const MAX_LOOKAHEAD: usize = 6;

const SARA_AA: char = '\u{0E32}'; // า
const SARA_AM: char = '\u{0E33}'; // ำ
const SARA_A: char = '\u{0E30}'; // ะ
const MAI_HAN_AKAT: char = '\u{0E31}'; // ั
const SARA_I: char = '\u{0E34}'; // ิ
const SARA_II: char = '\u{0E35}'; // ี
const SARA_UE: char = '\u{0E36}'; // ึ
const SARA_UEE: char = '\u{0E37}'; // ื
const SARA_U: char = '\u{0E38}'; // ุ
const SARA_UU: char = '\u{0E39}'; // ู
const PHINTHU: char = '\u{0E3A}'; // ฺ
const SARA_E: char = '\u{0E40}'; // เ
const SARA_AE: char = '\u{0E41}'; // แ
const SARA_O: char = '\u{0E42}'; // โ
const SARA_AI_MAIMUAN: char = '\u{0E43}'; // ใ
const SARA_AI_MAIMALAI: char = '\u{0E44}'; // ไ
const MAITAIKHU: char = '\u{0E47}'; // ็
const THANTHAKHAT: char = '\u{0E4C}'; // ์
const RO_RUA: char = '\u{0E23}'; // ร
const YO_YAK: char = '\u{0E22}'; // ย
const WO_WAEN: char = '\u{0E27}'; // ว
const O_ANG: char = '\u{0E2D}'; // อ

#[inline]
const fn is_consonant(c: char) -> bool {
    matches!(c, '\u{0E01}'..='\u{0E2E}')
}

#[inline]
const fn is_tone(c: char) -> bool {
    matches!(c, '\u{0E48}'..='\u{0E4B}')
}

#[inline]
const fn is_combining_thai(c: char) -> bool {
    matches!(c, '\u{0E31}' | '\u{0E34}'..='\u{0E3A}' | '\u{0E47}'..='\u{0E4E}')
}

#[inline]
const fn is_simple_attached_vowel(c: char) -> bool {
    matches!(c, SARA_I | SARA_II | SARA_UE | SARA_U | SARA_UU)
}

/// Zero-copy iterator yielding Thai Character Cluster (`&str`) slices.
#[derive(Debug, Clone)]
pub struct TccIter<'a> {
    text: &'a str,
    byte_pos: usize,
}

impl<'a> TccIter<'a> {
    /// Creates a new TCC iterator over `text`.
    #[must_use]
    pub const fn new(text: &'a str) -> Self {
        Self { text, byte_pos: 0 }
    }
}

/// Determines how many characters (`1..=buf.len()`) form the next TCC cluster.
fn match_tcc_len(buf: &[char]) -> usize {
    let first = match buf.first() {
        Some(&c) => c,
        None => return 0,
    };

    match first {
        SARA_E => match_sara_e(buf),
        SARA_AE => match_sara_ae(buf),
        SARA_O => match_sara_o(buf),
        SARA_AI_MAIMUAN | SARA_AI_MAIMALAI => match_sara_ai(buf),
        c if is_consonant(c) => match_consonant(buf),
        _ => 1,
    }
}

fn match_sara_e(buf: &[char]) -> usize {
    if !matches!(buf.get(1), Some(&c) if is_consonant(c)) {
        return 1;
    }

    match buf.get(2) {
        Some(&MAITAIKHU) => {
            // เ C ็ C (e.g., เป็ด, เด็ก)
            if matches!(buf.get(3), Some(&c) if is_consonant(c)) {
                4
            } else {
                3
            }
        }
        Some(&SARA_II) => {
            // เ C ี T? ย ะ? (e.g., เสีย, เกียะ, เบี้ย)
            let mut k = 3;
            if matches!(buf.get(k), Some(&c) if is_tone(c)) {
                k += 1;
            }
            if buf.get(k) == Some(&YO_YAK) {
                k += 1;
                if buf.get(k) == Some(&SARA_A) {
                    k += 1;
                }
            }
            k
        }
        Some(&SARA_UEE) => {
            // เ C ื T? อ ะ? (e.g., เสือ, เกือะ, เพื่อ)
            let mut k = 3;
            if matches!(buf.get(k), Some(&c) if is_tone(c)) {
                k += 1;
            }
            if buf.get(k) == Some(&O_ANG) {
                k += 1;
                if buf.get(k) == Some(&SARA_A) {
                    k += 1;
                }
            }
            k
        }
        Some(&SARA_I) => {
            // เ C ิ T? (e.g., เดิน -> เดิ | น)
            let mut k = 3;
            if matches!(buf.get(k), Some(&c) if is_tone(c)) {
                k += 1;
            }
            k
        }
        _ => {
            // เ C T? า ะ? | เ C T? ะ | เ C T?
            let mut k = 2;
            if matches!(buf.get(k), Some(&c) if is_tone(c)) {
                k += 1;
            }
            if buf.get(k) == Some(&SARA_AA) {
                k += 1;
                if buf.get(k) == Some(&SARA_A) {
                    k += 1;
                }
            } else if buf.get(k) == Some(&SARA_A) {
                k += 1;
            }
            k
        }
    }
}

fn match_sara_ae(buf: &[char]) -> usize {
    if !matches!(buf.get(1), Some(&c) if is_consonant(c)) {
        return 1;
    }

    if buf.get(2) == Some(&MAITAIKHU) {
        // แ C ็ C (e.g., แข็ง)
        return if matches!(buf.get(3), Some(&c) if is_consonant(c)) {
            4
        } else {
            3
        };
    }

    // แ C T? ะ? (e.g., แกะ, แม่, และ)
    let mut k = 2;
    if matches!(buf.get(k), Some(&c) if is_tone(c)) {
        k += 1;
    }
    if buf.get(k) == Some(&SARA_A) {
        k += 1;
    }
    k
}

fn match_sara_o(buf: &[char]) -> usize {
    if !matches!(buf.get(1), Some(&c) if is_consonant(c)) {
        return 1;
    }

    // โ C T? ะ? (e.g., โต๊ะ, โล)
    let mut k = 2;
    if matches!(buf.get(k), Some(&c) if is_tone(c)) {
        k += 1;
    }
    if buf.get(k) == Some(&SARA_A) {
        k += 1;
    }
    k
}

fn match_sara_ai(buf: &[char]) -> usize {
    if !matches!(buf.get(1), Some(&c) if is_consonant(c)) {
        return 1;
    }

    // [ใไ] C T? (e.g., ใน, ได้, ไม่)
    let mut k = 2;
    if matches!(buf.get(k), Some(&c) if is_tone(c)) {
        k += 1;
    }
    k
}

fn match_consonant(buf: &[char]) -> usize {
    match buf.get(1) {
        Some(&MAI_HAN_AKAT) => {
            // C ั T? ว ะ | C ั T? C (e.g., กัน, จัวะ, วัน)
            let mut k = 2;
            if matches!(buf.get(k), Some(&c) if is_tone(c)) {
                k += 1;
            }
            if buf.get(k) == Some(&WO_WAEN) && buf.get(k + 1) == Some(&SARA_A) {
                k + 2
            } else if matches!(buf.get(k), Some(&c) if is_consonant(c)) {
                k + 1
            } else {
                k
            }
        }
        Some(&SARA_UEE) => {
            // C ื T? C (e.g., คือ, มือ, คืน, ชื่น)
            let mut k = 2;
            if matches!(buf.get(k), Some(&c) if is_tone(c)) {
                k += 1;
            }
            if matches!(buf.get(k), Some(&c) if is_consonant(c)) {
                k + 1
            } else {
                k
            }
        }
        Some(&v) if is_simple_attached_vowel(v) => {
            // C [ิีึุู] (T | ์)? ะ? (e.g., ดี, ที่, ธุ์, ธิ์)
            let mut k = 2;
            if matches!(buf.get(k), Some(&c) if is_tone(c) || c == THANTHAKHAT) {
                k += 1;
            }
            if buf.get(k) == Some(&SARA_A) {
                k += 1;
            }
            k
        }
        Some(&MAITAIKHU | &THANTHAKHAT | &PHINTHU) => 2,
        Some(&RO_RUA)
            if buf.get(2) == Some(&RO_RUA)
                && !matches!(buf.get(3), Some(&c) if is_combining_thai(c)) =>
        {
            // C ร ร (ร หัน, e.g., กรรม -> กรร | ม, ธรรม -> ธรร | ม)
            3
        }
        _ => {
            // C T? (ำ | า ะ? | ะ | ์)?
            let mut k = 1;
            if matches!(buf.get(k), Some(&c) if is_tone(c)) {
                k += 1;
            }
            match buf.get(k) {
                Some(&SARA_AM | &SARA_A | &THANTHAKHAT) => k + 1,
                Some(&SARA_AA) => {
                    k += 1;
                    if buf.get(k) == Some(&SARA_A) {
                        k += 1;
                    }
                    k
                }
                _ => k,
            }
        }
    }
}

impl<'a> Iterator for TccIter<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        let rest = self.text.get(self.byte_pos..)?;
        if rest.is_empty() {
            return None;
        }

        let mut chars = ['\0'; MAX_LOOKAHEAD];
        let mut end_offsets = [0usize; MAX_LOOKAHEAD];
        let mut count = 0usize;

        for (idx, ch) in rest.char_indices().take(MAX_LOOKAHEAD) {
            chars[count] = ch;
            end_offsets[count] = idx + ch.len_utf8();
            count += 1;
        }

        let cluster_chars = match_tcc_len(&chars[..count]);
        let byte_len = *end_offsets.get(cluster_chars.saturating_sub(1))?;

        let start = self.byte_pos;
        let end = start + byte_len;
        self.byte_pos = end;

        self.text.get(start..end)
    }
}

/// Returns a zero-copy iterator over Thai Character Clusters (TCC) in `text`.
#[must_use]
pub const fn tcc_iter(text: &str) -> TccIter<'_> {
    TccIter::new(text)
}

/// Returns sorted UTF-8 byte offsets representing valid TCC split boundaries,
/// always starting at `0` and ending at `text.len()`.
#[must_use]
pub fn tcc_boundaries(text: &str) -> Vec<usize> {
    let mut boundaries = Vec::with_capacity(text.len() / 3 + 2);
    boundaries.push(0);

    let mut offset = 0usize;
    for cluster in tcc_iter(text) {
        offset += cluster.len();
        boundaries.push(offset);
    }

    boundaries
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clusters(text: &str) -> Vec<&str> {
        tcc_iter(text).collect()
    }

    #[test]
    fn empty_string_produces_no_clusters() {
        assert!(clusters("").is_empty());
        assert_eq!(tcc_boundaries(""), vec![0]);
    }

    #[test]
    fn groups_sara_e_compounds_correctly() {
        assert_eq!(clusters("เกาะ"), vec!["เกาะ"]);
        assert_eq!(clusters("เป็ด"), vec!["เป็ด"]);
        assert_eq!(clusters("เสือ"), vec!["เสือ"]);
        assert_eq!(clusters("เสีย"), vec!["เสีย"]);
        assert_eq!(clusters("เบี้ย"), vec!["เบี้ย"]);
        assert_eq!(clusters("เก่า"), vec!["เก่า"]);
        // เทออก must allow splitting between เท and ออก
        assert_eq!(clusters("เทออก"), vec!["เท", "อ", "อ", "ก"]);
    }

    #[test]
    fn groups_sara_ae_o_ai_correctly() {
        assert_eq!(clusters("แข็ง"), vec!["แข็ง"]);
        assert_eq!(clusters("แม่และแกะ"), vec!["แม่", "และ", "แกะ"]);
        assert_eq!(clusters("โต๊ะในบ้าน"), vec!["โต๊ะ", "ใน", "บ้า", "น"]);
    }

    #[test]
    fn groups_consonant_vowels_karan_and_ro_han() {
        assert_eq!(clusters("กันวันรัก"), vec!["กัน", "วัน", "รัก"]);
        assert_eq!(clusters("ก่ำน้ำทำ"), vec!["ก่ำ", "น้ำ", "ทำ"]);
        assert_eq!(clusters("คือมือคืน"), vec!["คือ", "มือ", "คืน"]);
        assert_eq!(clusters("พันธุ์สัตว์"), vec!["พัน", "ธุ์", "สัต", "ว์"]);
        assert_eq!(clusters("ธรรมกรรม"), vec!["ธรร", "ม", "กรร", "ม"]);
        // นครรัฐ: second ร has ั so it must not merge into ค ร ร
        assert_eq!(clusters("นครรัฐ"), vec!["น", "ค", "ร", "รัฐ"]);
    }

    #[test]
    fn preserves_ambiguous_word_boundaries() {
        // ตากลม can be ตาก+ลม or ตา+กลม
        assert_eq!(clusters("ตากลม"), vec!["ตา", "ก", "ล", "ม"]);
        // ไปหามเหสี
        assert_eq!(clusters("ไปหามเหสี"), vec!["ไป", "หา", "ม", "เห", "สี"]);
    }

    #[test]
    fn handles_emoji_urls_and_mixed_text_safely() {
        let text = "Go!🚀ก่ำ";
        let parts = clusters(text);
        assert_eq!(parts, vec!["G", "o", "!", "🚀", "ก่ำ"]);

        let bounds = tcc_boundaries(text);
        assert_eq!(bounds.first(), Some(&0));
        assert_eq!(bounds.last(), Some(&text.len()));
        for &b in &bounds {
            assert!(text.is_char_boundary(b));
        }
    }
}
