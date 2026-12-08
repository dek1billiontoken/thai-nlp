//! Thai calendar helpers: Buddhist Era (พ.ศ.) ↔ Common Era (ค.ศ.), Thai month
//! and weekday names, and Thai-style date formatting/parsing.
//!
//! Dates are plain `(year CE, month 1–12, day)` tuples so this module needs no
//! date library.

/// Years between the Buddhist Era and the Common Era (พ.ศ. = ค.ศ. + 543).
pub const BE_OFFSET: i32 = 543;

/// Full Thai month names, January first.
pub const THAI_MONTHS: [&str; 12] = [
    "มกราคม",
    "กุมภาพันธ์",
    "มีนาคม",
    "เมษายน",
    "พฤษภาคม",
    "มิถุนายน",
    "กรกฎาคม",
    "สิงหาคม",
    "กันยายน",
    "ตุลาคม",
    "พฤศจิกายน",
    "ธันวาคม",
];

/// Abbreviated Thai month names, January first.
pub const THAI_MONTHS_ABBR: [&str; 12] = [
    "ม.ค.",
    "ก.พ.",
    "มี.ค.",
    "เม.ย.",
    "พ.ค.",
    "มิ.ย.",
    "ก.ค.",
    "ส.ค.",
    "ก.ย.",
    "ต.ค.",
    "พ.ย.",
    "ธ.ค.",
];

/// Thai weekday names, Sunday first.
pub const THAI_WEEKDAYS: [&str; 7] = ["อาทิตย์", "จันทร์", "อังคาร", "พุธ", "พฤหัสบดี", "ศุกร์", "เสาร์"];

/// ค.ศ. → พ.ศ.
#[must_use]
pub const fn ce_to_be(year_ce: i32) -> i32 {
    year_ce + BE_OFFSET
}

/// พ.ศ. → ค.ศ.
#[must_use]
pub const fn be_to_ce(year_be: i32) -> i32 {
    year_be - BE_OFFSET
}

const fn is_leap(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

/// Days in `month` (1–12) of `year_ce`; `0` for an invalid month.
#[must_use]
pub const fn days_in_month(year_ce: i32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap(year_ce) => 29,
        2 => 28,
        _ => 0,
    }
}

/// Day of week, `0` = Sunday (Sakamoto's method, proleptic Gregorian).
/// `None` for an invalid date.
#[must_use]
pub fn weekday(year_ce: i32, month: u32, day: u32) -> Option<usize> {
    if day == 0 || day > days_in_month(year_ce, month) {
        return None;
    }
    const T: [i32; 12] = [0, 3, 2, 5, 0, 3, 5, 1, 4, 6, 2, 4];
    let y = if month < 3 { year_ce - 1 } else { year_ce };
    let t = T.get(month as usize - 1).copied()?;
    let d = (y + y / 4 - y / 100 + y / 400 + t + day as i32).rem_euclid(7);
    usize::try_from(d).ok()
}

/// Formats a date the long Thai way:
/// `วันอังคารที่ 8 ธันวาคม พ.ศ. 2569`. `None` for an invalid date.
#[must_use]
pub fn format_thai_date(year_ce: i32, month: u32, day: u32) -> Option<String> {
    let wd = THAI_WEEKDAYS.get(weekday(year_ce, month, day)?)?;
    let m = THAI_MONTHS.get(month as usize - 1)?;
    Some(format!("วัน{wd}ที่ {day} {m} พ.ศ. {}", ce_to_be(year_ce)))
}

/// Formats a date the short Thai way: `8 ธ.ค. 69`. `None` for an invalid date.
#[must_use]
pub fn format_thai_date_short(year_ce: i32, month: u32, day: u32) -> Option<String> {
    weekday(year_ce, month, day)?;
    let m = THAI_MONTHS_ABBR.get(month as usize - 1)?;
    Some(format!(
        "{day} {m} {:02}",
        ce_to_be(year_ce).rem_euclid(100)
    ))
}

/// Month number (1–12) for a full or abbreviated Thai month name.
#[must_use]
pub fn thai_month_number(name: &str) -> Option<u32> {
    let name = name.trim();
    THAI_MONTHS
        .iter()
        .position(|&m| m == name)
        .or_else(|| THAI_MONTHS_ABBR.iter().position(|&m| m == name))
        .or_else(|| {
            // Abbreviation written without the dots, e.g. "ธค".
            let bare: String = name.chars().filter(|&c| c != '.').collect();
            THAI_MONTHS_ABBR
                .iter()
                .position(|m| m.chars().filter(|&c| c != '.').collect::<String>() == bare)
        })
        .and_then(|i| u32::try_from(i + 1).ok())
}

/// Parses a Thai date such as `8 ธันวาคม 2569`, `วันที่ 8 ธ.ค. พ.ศ. 2569`,
/// `๘ ธ.ค. ๖๙` or `8 ธันวาคม ค.ศ. 2026` into `(year CE, month, day)`.
///
/// The year is read as พ.ศ. unless `ค.ศ.` precedes it; a two-digit year is
/// พ.ศ. 25xx. Returns `None` when no valid date is found.
#[must_use]
pub fn parse_thai_date(text: &str) -> Option<(i32, u32, u32)> {
    let text = crate::numbers::thai_digits_to_arabic(text);
    let words: Vec<&str> = text.split_whitespace().collect();
    let mut day: Option<u32> = None;
    let mut month: Option<u32> = None;
    let mut year: Option<i32> = None;
    let mut ce = false;
    for w in words {
        let w = w.trim_start_matches("วันที่").trim_start_matches("ที่");
        if w.is_empty() {
            continue;
        }
        if w == "ค.ศ." || w == "คศ" {
            ce = true;
            continue;
        }
        if w == "พ.ศ." || w == "พศ" {
            continue;
        }
        if let Some(m) = thai_month_number(w) {
            month = Some(m);
            continue;
        }
        if let Ok(n) = w.parse::<i32>() {
            if month.is_none() && day.is_none() {
                day = u32::try_from(n).ok();
            } else if month.is_some() && year.is_none() {
                year = Some(n);
            }
        }
    }
    let (d, m, y) = (day?, month?, year?);
    let y_ce = match (ce, y) {
        (true, y) => y,
        (false, y) if (0..100).contains(&y) => be_to_ce(2500 + y),
        (false, y) => be_to_ce(y),
    };
    weekday(y_ce, m, d)?;
    Some((y_ce, m, d))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn era_conversion() {
        assert_eq!(ce_to_be(2026), 2569);
        assert_eq!(be_to_ce(2569), 2026);
    }

    #[test]
    fn weekday_and_format() {
        assert_eq!(weekday(2026, 12, 8), Some(2)); // Tuesday
        assert_eq!(weekday(2024, 2, 30), None);
        assert_eq!(
            format_thai_date(2026, 12, 8).as_deref(),
            Some("วันอังคารที่ 8 ธันวาคม พ.ศ. 2569")
        );
        assert_eq!(
            format_thai_date_short(2026, 12, 8).as_deref(),
            Some("8 ธ.ค. 69")
        );
    }

    #[test]
    fn parse_dates() {
        assert_eq!(parse_thai_date("8 ธันวาคม 2569"), Some((2026, 12, 8)));
        assert_eq!(parse_thai_date("วันที่ 8 ธ.ค. พ.ศ. 2569"), Some((2026, 12, 8)));
        assert_eq!(parse_thai_date("๘ ธ.ค. ๖๙"), Some((2026, 12, 8)));
        assert_eq!(parse_thai_date("29 กุมภาพันธ์ ค.ศ. 2024"), Some((2024, 2, 29)));
        assert_eq!(parse_thai_date("30 กุมภาพันธ์ 2567"), None);
        assert_eq!(parse_thai_date("ไม่มีวันที่"), None);
        assert_eq!(thai_month_number("ธค"), Some(12));
    }
}
