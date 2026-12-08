//! Thai numerals: digit conversion, numbers to Thai words, Thai words to
//! numbers, and baht amounts in words (`bahttext`).

const THAI_DIGITS: [char; 10] = ['๐', '๑', '๒', '๓', '๔', '๕', '๖', '๗', '๘', '๙'];
const DIGIT_WORDS: [&str; 10] = [
    "ศูนย์",
    "หนึ่ง",
    "สอง",
    "สาม",
    "สี่",
    "ห้า",
    "หก",
    "เจ็ด",
    "แปด",
    "เก้า",
];
const PLACE_WORDS: [&str; 6] = ["", "สิบ", "ร้อย", "พัน", "หมื่น", "แสน"];

/// Replaces Thai digits (๐–๙) with ASCII digits; other characters unchanged.
#[must_use]
pub fn thai_digits_to_arabic(text: &str) -> String {
    text.chars()
        .map(|c| match c {
            '\u{0E50}'..='\u{0E59}' => char::from(b'0' + (u32::from(c) - 0x0E50) as u8),
            _ => c,
        })
        .collect()
}

/// Replaces ASCII digits with Thai digits (๐–๙); other characters unchanged.
#[must_use]
pub fn arabic_digits_to_thai(text: &str) -> String {
    text.chars()
        .map(|c| match c.to_digit(10) {
            Some(d) if c.is_ascii_digit() => THAI_DIGITS.get(d as usize).copied().unwrap_or(c),
            _ => c,
        })
        .collect()
}

/// Reads 0..=999_999 (one "ล้าน" group) into `out`; `0` writes nothing.
fn push_group(out: &mut String, n: u64) {
    let digits: Vec<u64> = {
        let mut v = Vec::with_capacity(6);
        let mut m = n;
        while m > 0 {
            v.push(m % 10);
            m /= 10;
        }
        v
    };
    for place in (0..digits.len()).rev() {
        let d = digits.get(place).copied().unwrap_or(0);
        if d == 0 {
            continue;
        }
        let word = match (place, d) {
            (1, 1) => "",
            (1, 2) => "ยี่",
            (0, 1) if n > 9 => "เอ็ด",
            _ => DIGIT_WORDS.get(d as usize).copied().unwrap_or(""),
        };
        out.push_str(word);
        out.push_str(PLACE_WORDS.get(place).copied().unwrap_or(""));
    }
}

/// Reads a non-negative integer in Thai words, e.g. `21` → `ยี่สิบเอ็ด`,
/// `1_000_001` → `หนึ่งล้านเอ็ด`.
#[must_use]
pub fn num_to_thaiword(n: u64) -> String {
    if n == 0 {
        return DIGIT_WORDS[0].to_string();
    }
    // Split into groups of six digits, most significant first.
    let mut groups = Vec::new();
    let mut m = n;
    while m > 0 {
        groups.push(m % 1_000_000);
        m /= 1_000_000;
    }
    let mut out = String::new();
    let last = groups.len() - 1;
    for (i, &g) in groups.iter().enumerate().rev() {
        if g == 1 && i == 0 && last > 0 {
            // A trailing lone 1 after millions reads "เอ็ด" (1,000,001 → หนึ่งล้านเอ็ด).
            out.push_str("เอ็ด");
        } else {
            push_group(&mut out, g);
        }
        if i > 0 {
            out.push_str("ล้าน");
        }
    }
    out
}

/// Reads a signed integer in Thai words (`ลบ` for negatives).
#[must_use]
pub fn int_to_thaiword(n: i64) -> String {
    if n < 0 {
        format!("ลบ{}", num_to_thaiword(n.unsigned_abs()))
    } else {
        num_to_thaiword(n.unsigned_abs())
    }
}

/// Reads a baht amount in words as on Thai cheques and receipts:
/// `1250.50` → `หนึ่งพันสองร้อยห้าสิบบาทห้าสิบสตางค์`, `100` → `หนึ่งร้อยบาทถ้วน`.
///
/// Takes the amount as text (`"1,250.50"`, Thai digits allowed) so no float
/// rounding happens; satang beyond two places are rounded half up.
/// Returns `None` for text that is not a non-negative decimal number.
#[must_use]
pub fn bahttext(amount: &str) -> Option<String> {
    let cleaned: String = thai_digits_to_arabic(amount.trim())
        .chars()
        .filter(|&c| c != ',' && c != '_')
        .collect();
    let (int_part, frac_part) = match cleaned.split_once('.') {
        Some((i, f)) => (i, f),
        None => (cleaned.as_str(), ""),
    };
    if int_part.is_empty() && frac_part.is_empty() {
        return None;
    }
    if !int_part.bytes().all(|b| b.is_ascii_digit())
        || !frac_part.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let mut baht: u64 = if int_part.is_empty() {
        0
    } else {
        int_part.parse().ok()?
    };
    let mut f = frac_part.bytes().map(|b| u64::from(b - b'0'));
    let tens = f.next().unwrap_or(0);
    let ones = f.next().unwrap_or(0);
    let mut satang = tens * 10 + ones;
    if f.next().unwrap_or(0) >= 5 {
        satang += 1;
    }
    if satang == 100 {
        baht = baht.checked_add(1)?;
        satang = 0;
    }
    let mut out = String::new();
    if baht > 0 {
        out.push_str(&num_to_thaiword(baht));
        out.push_str("บาท");
    }
    if satang == 0 {
        if baht == 0 {
            out.push_str("ศูนย์บาท");
        }
        out.push_str("ถ้วน");
    } else {
        out.push_str(&num_to_thaiword(satang));
        out.push_str("สตางค์");
    }
    Some(out)
}

/// Parses Thai number words back to an integer: `ยี่สิบเอ็ด` → `21`,
/// `สามล้านห้าแสน` → `3_500_000`, `ลบสิบ` → `-10`. Returns `None` on any
/// unknown word or overflow.
#[must_use]
pub fn thaiword_to_num(text: &str) -> Option<i64> {
    let mut rest: &str = text.trim();
    let negative = if let Some(r) = rest.strip_prefix("ลบ") {
        rest = r;
        true
    } else {
        false
    };
    if rest.is_empty() {
        return None;
    }
    let units: [(&str, u64); 11] = [
        ("ศูนย์", 0),
        ("หนึ่ง", 1),
        ("เอ็ด", 1),
        ("ยี่", 2),
        ("สอง", 2),
        ("สาม", 3),
        ("สี่", 4),
        ("ห้า", 5),
        ("หก", 6),
        ("เจ็ด", 7),
        ("แปด", 8),
    ];
    let places: [(&str, u64); 5] = [
        ("สิบ", 10),
        ("ร้อย", 100),
        ("พัน", 1_000),
        ("หมื่น", 10_000),
        ("แสน", 100_000),
    ];
    let mut total: u64 = 0; // completed millions part
    let mut group: u64 = 0; // current < 1,000,000 group
    let mut pending: Option<u64> = None; // digit waiting for its place
    while !rest.is_empty() {
        if let Some(r) = rest.strip_prefix("เก้า") {
            pending = Some(9);
            rest = r;
            continue;
        }
        if let Some(r) = rest.strip_prefix("ล้าน") {
            group = group.checked_add(pending.take().unwrap_or(0))?;
            let base = total.checked_add(group)?;
            total = base.checked_mul(1_000_000)?;
            group = 0;
            rest = r;
            continue;
        }
        if let Some(&(w, v)) = places.iter().find(|(w, _)| rest.starts_with(w)) {
            let d = pending.take().unwrap_or(1);
            group = group.checked_add(d.checked_mul(v)?)?;
            rest = rest.get(w.len()..)?;
            continue;
        }
        if let Some(&(w, v)) = units.iter().find(|(w, _)| rest.starts_with(w)) {
            if pending.is_some() {
                return None;
            }
            pending = Some(v);
            rest = rest.get(w.len()..)?;
            continue;
        }
        return None;
    }
    let value = total
        .checked_add(group)?
        .checked_add(pending.unwrap_or(0))?;
    let signed = i64::try_from(value).ok()?;
    Some(if negative { -signed } else { signed })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn digit_conversion_roundtrips() {
        assert_eq!(
            thai_digits_to_arabic("พ.ศ. ๒๕๖๙ ราคา ๑,๒๕๐"),
            "พ.ศ. 2569 ราคา 1,250"
        );
        assert_eq!(arabic_digits_to_thai("2569"), "๒๕๖๙");
    }

    #[test]
    fn numbers_to_words() {
        let cases = [
            (0, "ศูนย์"),
            (1, "หนึ่ง"),
            (10, "สิบ"),
            (11, "สิบเอ็ด"),
            (20, "ยี่สิบ"),
            (21, "ยี่สิบเอ็ด"),
            (101, "หนึ่งร้อยเอ็ด"),
            (110, "หนึ่งร้อยสิบ"),
            (1_250, "หนึ่งพันสองร้อยห้าสิบ"),
            (1_000_000, "หนึ่งล้าน"),
            (1_000_001, "หนึ่งล้านเอ็ด"),
            (2_011_021, "สองล้านหนึ่งหมื่นหนึ่งพันยี่สิบเอ็ด"),
            (21_000_000, "ยี่สิบเอ็ดล้าน"),
        ];
        for (n, w) in cases {
            assert_eq!(num_to_thaiword(n), w, "{n}");
            assert_eq!(thaiword_to_num(w), Some(n as i64), "{w}");
        }
        assert_eq!(int_to_thaiword(-5), "ลบห้า");
        assert_eq!(thaiword_to_num("ลบห้า"), Some(-5));
        assert_eq!(thaiword_to_num("เก้าสิบเก้า"), Some(99));
        assert_eq!(thaiword_to_num("แมว"), None);
    }

    #[test]
    fn baht_text() {
        assert_eq!(
            bahttext("1,250.50").as_deref(),
            Some("หนึ่งพันสองร้อยห้าสิบบาทห้าสิบสตางค์")
        );
        assert_eq!(bahttext("100").as_deref(), Some("หนึ่งร้อยบาทถ้วน"));
        assert_eq!(bahttext("0.25").as_deref(), Some("ยี่สิบห้าสตางค์"));
        assert_eq!(bahttext("0").as_deref(), Some("ศูนย์บาทถ้วน"));
        assert_eq!(bahttext("๒๑.๐๑").as_deref(), Some("ยี่สิบเอ็ดบาทหนึ่งสตางค์"));
        assert_eq!(bahttext("9.999").as_deref(), Some("สิบบาทถ้วน"));
        assert_eq!(bahttext("abc"), None);
        assert_eq!(bahttext("-5"), None);
    }
}
