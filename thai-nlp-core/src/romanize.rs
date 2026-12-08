//! Rule-based romanization in the Royal Thai General System of Transcription
//! (RTGS, ราชบัณฑิตยสถาน): no tones, no vowel length.
//!
//! A word is read syllable by syllable: leading vowel, initial consonant or
//! cluster (`กร`, `ปล`, `ขว`, silent `ห`/`อ` before sonorants, silent `ร` after
//! `จ ศ ส`, `ทร` = s), vowel, final consonant class. Consonants with no written
//! vowel are read as `Ca` / `CoC` by the length of the bare run. Letters under
//! the thanthakhat (`์`) are silent. Irregular readings (linking vowels in
//! compounds such as ราชบุรี) are not in the rules; pass the word in a
//! dictionary of exceptions where they matter ([`Romanizer::with_lexicon`]).

use std::collections::HashMap;

fn is_cons(c: char) -> bool {
    ('\u{0E01}'..='\u{0E2E}').contains(&c) && c != 'ฤ' && c != 'ฦ'
}

fn is_lead(c: char) -> bool {
    ('\u{0E40}'..='\u{0E44}').contains(&c)
}

fn is_tone(c: char) -> bool {
    ('\u{0E48}'..='\u{0E4B}').contains(&c)
}

/// Vowel signs written after, above or below a consonant.
fn is_vowel_sign(c: char) -> bool {
    matches!(
        c,
        'ะ' | 'ั' | 'า' | 'ำ' | 'ิ' | 'ี' | 'ึ' | 'ื' | 'ุ' | 'ู' | '็' | 'ๅ'
    )
}

fn initial(c: char) -> &'static str {
    match c {
        'ก' => "k",
        'ข' | 'ฃ' | 'ค' | 'ฅ' | 'ฆ' => "kh",
        'ง' => "ng",
        'จ' | 'ฉ' | 'ช' | 'ฌ' => "ch",
        'ซ' | 'ศ' | 'ษ' | 'ส' => "s",
        'ญ' | 'ย' => "y",
        'ฎ' | 'ด' => "d",
        'ฏ' | 'ต' => "t",
        'ฐ' | 'ฑ' | 'ฒ' | 'ถ' | 'ท' | 'ธ' => "th",
        'ณ' | 'น' => "n",
        'บ' => "b",
        'ป' => "p",
        'ผ' | 'พ' | 'ภ' => "ph",
        'ฝ' | 'ฟ' => "f",
        'ม' => "m",
        'ร' => "r",
        'ล' | 'ฬ' => "l",
        'ว' => "w",
        'ห' | 'ฮ' => "h",
        _ => "",
    }
}

fn final_sound(c: char) -> &'static str {
    match c {
        'ก' | 'ข' | 'ฃ' | 'ค' | 'ฅ' | 'ฆ' => "k",
        'ง' => "ng",
        'จ' | 'ฉ' | 'ช' | 'ซ' | 'ฌ' | 'ฎ' | 'ฏ' | 'ฐ' | 'ฑ' | 'ฒ' | 'ด' | 'ต' | 'ถ' | 'ท' | 'ธ'
        | 'ศ' | 'ษ' | 'ส' => "t",
        'ญ' | 'ณ' | 'น' | 'ร' | 'ล' | 'ฬ' => "n",
        'บ' | 'ป' | 'พ' | 'ฟ' | 'ภ' => "p",
        'ม' => "m",
        'ย' => "i",
        'ว' => "o",
        _ => "",
    }
}

fn is_sonorant(c: char) -> bool {
    matches!(c, 'ง' | 'ญ' | 'น' | 'ม' | 'ย' | 'ร' | 'ล' | 'ว')
}

/// Second letter of a true initial cluster after `first`.
fn cluster_second(first: char, second: char) -> bool {
    match second {
        'ร' => matches!(
            first,
            'ก' | 'ข'
                | 'ค'
                | 'ป'
                | 'พ'
                | 'ผ'
                | 'ต'
                | 'บ'
                | 'ด'
                | 'ฟ'
                | 'จ'
                | 'ศ'
                | 'ส'
                | 'ท'
        ),
        'ล' => matches!(first, 'ก' | 'ข' | 'ค' | 'ป' | 'ผ' | 'พ' | 'บ' | 'ฟ'),
        'ว' => matches!(first, 'ก' | 'ข' | 'ค'),
        _ => false,
    }
}

struct Word {
    cs: Vec<char>,
}

impl Word {
    fn at(&self, i: usize) -> Option<char> {
        self.cs.get(i).copied()
    }

    /// Index of the first non-tone-mark at or after `i`.
    fn skip_tones(&self, mut i: usize) -> usize {
        while self.at(i).is_some_and(is_tone) {
            i += 1;
        }
        i
    }

    /// Whether the consonant at `k` carries a written vowel of its own (so it
    /// starts a syllable and cannot be the final of the one before).
    fn owns_vowel(&self, k: usize) -> bool {
        let m = self.skip_tones(k + 1);
        match self.at(m) {
            Some(c) if is_vowel_sign(c) => true,
            Some('อ') => !self.at(self.skip_tones(m + 1)).is_some_and(is_vowel_sign),
            Some('ฤ') => true,
            Some('ว')
                if self.at(m + 1).is_some_and(is_cons)
                    && !self.ua_is_initial(m)
                    && !(self.at(m + 1) == Some('ร') && self.at(m + 2) == Some('ร')) =>
            {
                true
            }
            Some(c2) if is_cons(c2) => {
                let c = self.cs[k];
                (cluster_second(c, c2) || (c == 'ห' && is_sonorant(c2)) || (c == 'อ' && c2 == 'ย'))
                    && self.at(self.skip_tones(m + 1)).is_some_and(is_vowel_sign)
            }
            _ => false,
        }
    }

    /// Whether the `ว` at `m` starts a syllable itself (has a vowel sign).
    fn ua_is_initial(&self, m: usize) -> bool {
        self.at(self.skip_tones(m + 1)).is_some_and(is_vowel_sign)
    }

    /// Consonants from `k` with no written vowel, up to one that has a vowel or
    /// the end of the run of consonants.
    fn bare_run(&self, k: usize) -> usize {
        let mut r = 0;
        let mut p = k;
        while self.at(p).is_some_and(is_cons) && !self.owns_vowel(p) {
            r += 1;
            p = self.skip_tones(p + 1);
        }
        r
    }
}

/// Drops letters made silent by the thanthakhat, with a vowel written on them
/// (`ศักดิ์`) and the first letter of a silent `ทร์`/`ตร์` (`จันทร์`).
fn drop_silent(cs: &[char]) -> Vec<char> {
    let mut out: Vec<char> = Vec::with_capacity(cs.len());
    for &c in cs {
        if c != '์' {
            out.push(c);
            continue;
        }
        while out
            .last()
            .is_some_and(|&p| is_tone(p) || p == 'ิ' || p == 'ุ')
        {
            out.pop();
        }
        let removed = out.pop();
        let n = out.len();
        if removed.is_some_and(is_cons)
            && n >= 3
            && is_cons(out[n - 1])
            && is_cons(out[n - 2])
            && !is_cons(out[n - 3])
        {
            out.pop();
        }
    }
    out
}

fn romanize_thai_word(word: &str) -> String {
    let raw: Vec<char> = word.chars().filter(|&c| c != 'ฯ').collect();
    let w = Word {
        cs: drop_silent(&raw),
    };
    let n = w.cs.len();
    let mut out = String::new();
    let mut i = 0;
    while i < n {
        let c = w.cs[i];
        if c == 'ฤ' || c == 'ฦ' {
            i += 1;
            let k = w.skip_tones(i);
            let closed =
                w.at(k).is_some_and(|f| is_cons(f) && !w.owns_vowel(k)) && w.bare_run(k) == 1;
            if c == 'ฤ' && closed {
                out.push_str("ri");
                out.push_str(final_sound(w.cs[k]));
                i = k + 1;
            } else {
                out.push_str(if c == 'ฤ' { "rue" } else { "lue" });
            }
            continue;
        }
        let lead = if is_lead(c) {
            i += 1;
            Some(c)
        } else {
            None
        };
        let Some(mut first) = w.at(i).filter(|&c| is_cons(c)) else {
            if lead.is_some() {
                out.push_str(match lead {
                    Some('แ') => "ae",
                    Some('โ') => "o",
                    Some('ใ' | 'ไ') => "ai",
                    _ => "e",
                });
            }
            i += 1;
            continue;
        };
        // A leading vowel over two consonants that are not a cluster belongs
        // to the second; the first is read Ca (เจริญ, เฉลิม, เกษม, เสวก).
        if lead.is_some() {
            if let Some(s2) = w.at(i + 1).filter(|&c| is_cons(c)) {
                let silent_r = s2 == 'ร' && matches!(first, 'จ' | 'ศ' | 'ส');
                let joined = (cluster_second(first, s2) && !silent_r)
                    || (first == 'ห' && is_sonorant(s2))
                    || (first == 'อ' && s2 == 'ย');
                let v = w.at(w.skip_tones(i + 2));
                let takes_vowel = matches!(v, Some('ิ' | 'ี' | 'ื' | 'อ' | '็'));
                let c3 = w.skip_tones(i + 2);
                let closed = !w.owns_vowel(i + 1)
                    && w.at(c3)
                        .is_some_and(|c| is_cons(c) && c != 'ร' && !w.owns_vowel(c3));
                if !joined && (takes_vowel || closed) {
                    out.push_str(initial(first));
                    out.push('a');
                    i += 1;
                    first = s2;
                }
            }
        }
        let start = i;

        // Initial consonant or cluster.
        let mut ini = String::from(initial(first));
        i += 1;
        let second = w.at(i);
        let vowel_follows = |k: usize| lead.is_some() || w.owns_vowel(k);
        match second {
            Some(s) if first == 'ห' && is_sonorant(s) && vowel_follows(i) => {
                ini = initial(s).to_string();
                i += 1;
            }
            Some('ย') if first == 'อ' && vowel_follows(i) => {
                ini = "y".to_string();
                i += 1;
            }
            Some(s) if cluster_second(first, s) && vowel_follows(i) => {
                if s == 'ร' && matches!(first, 'จ' | 'ศ' | 'ส') {
                } else if s == 'ร' && first == 'ท' {
                    ini = "s".to_string();
                } else {
                    ini.push_str(initial(s));
                }
                i += 1;
            }
            Some('ฤ') => {
                ini.push_str(if matches!(first, 'ก' | 'ต' | 'ท' | 'ป' | 'ศ' | 'ส') {
                    "ri"
                } else {
                    "rue"
                });
                i += 1;
                out.push_str(&ini);
                ini.clear();
                // Read a final after ฤ like after a vowel.
                let j = w.skip_tones(i);
                if let Some(f) = w.at(j).filter(|&f| is_cons(f) && !w.owns_vowel(j)) {
                    if !w.bare_run(j).is_multiple_of(3) {
                        out.push_str(final_sound(f));
                        i = j + 1;
                    }
                }
                continue;
            }
            _ => {}
        }

        // Vowel.
        let j = w.skip_tones(i);
        let next = |k: usize| w.at(w.skip_tones(k));
        let (vowel, after, final_ok): (&str, usize, bool) = match lead {
            Some('เ') => match w.at(j) {
                Some('็') => ("e", j + 1, true),
                Some('ี') if next(j + 1) == Some('ย') => ("ia", w.skip_tones(j + 1) + 1, true),
                Some('ื') if next(j + 1) == Some('อ') => ("uea", w.skip_tones(j + 1) + 1, true),
                Some('า') if next(j + 1) == Some('ะ') => ("o", w.skip_tones(j + 1) + 1, false),
                Some('า') => ("ao", j + 1, false),
                Some('ิ') => ("oe", j + 1, true),
                Some('อ') => {
                    let k = if next(j + 1) == Some('ะ') {
                        w.skip_tones(j + 1) + 1
                    } else {
                        j + 1
                    };
                    ("oe", k, true)
                }
                Some('ะ') => ("e", j + 1, false),
                Some('ย') if !w.owns_vowel(j) => ("oei", j + 1, false),
                _ => ("e", j, true),
            },
            Some('แ') => match w.at(j) {
                Some('ะ') => ("ae", j + 1, false),
                Some('็') => ("ae", j + 1, true),
                _ => ("ae", j, true),
            },
            Some('โ') => match w.at(j) {
                Some('ะ') => ("o", j + 1, false),
                _ => ("o", j, true),
            },
            Some(_) => {
                let k = if w.at(j) == Some('ย') && !w.owns_vowel(j) {
                    j + 1
                } else {
                    j
                };
                ("ai", k, false)
            }
            None => match w.at(j) {
                Some('ั') => {
                    let k = w.skip_tones(j + 1);
                    if w.at(k) == Some('ว') {
                        ("ua", k + 1, true)
                    } else {
                        ("a", j + 1, true)
                    }
                }
                Some('ะ') => ("a", j + 1, false),
                Some('า') | Some('ๅ') => ("a", j + 1, true),
                Some('ำ') => ("am", j + 1, false),
                Some('ิ') | Some('ี') => ("i", j + 1, true),
                Some('ึ') => ("ue", j + 1, true),
                Some('ื') => {
                    let k = if next(j + 1) == Some('อ') {
                        w.skip_tones(j + 1) + 1
                    } else {
                        j + 1
                    };
                    ("ue", k, true)
                }
                Some('ุ') | Some('ู') => ("u", j + 1, true),
                Some('็') => ("o", j + 1, true),
                Some('อ') if !w.at(w.skip_tones(j + 1)).is_some_and(is_vowel_sign) => {
                    ("o", j + 1, true)
                }
                Some('ว')
                    if !w.owns_vowel(j)
                        && w.at(j + 1).is_some_and(is_cons)
                        && !(w.at(j + 1) == Some('ร') && w.at(j + 2) == Some('ร')) =>
                {
                    ("ua", j + 1, true)
                }
                Some('ร') if w.at(j + 1) == Some('ร') && !w.owns_vowel(j + 1) => {
                    let k = j + 2;
                    if w.at(k).is_some_and(|f| is_cons(f) && !w.owns_vowel(k)) {
                        ("a", k, true)
                    } else {
                        ("an", k, false)
                    }
                }
                _ => {
                    // No written vowel: Ca or CoC by the bare run's length.
                    let r = w.bare_run(start);
                    if r.is_multiple_of(3) || r == 1 {
                        ("a", j, false)
                    } else {
                        ("o", j, true)
                    }
                }
            },
        };
        out.push_str(&ini);
        out.push_str(vowel);
        i = after;

        // Final consonant.
        if final_ok {
            let k = w.skip_tones(i);
            if let Some(f) = w.at(k).filter(|&f| is_cons(f) && !w.owns_vowel(k)) {
                let take = if vowel == "o" && lead.is_none() && ini_bare(&w, start) {
                    true
                } else {
                    // After a vowel: a lone bare consonant is the final; of
                    // two, the first is the final unless they end the word
                    // (นายก: CoC); three at the end of a word take a final
                    // after a short vowel (ชุมพร) and read Ca-CoC after a long
                    // one (มหานคร). A short vowel's final before a silent ร
                    // (สมุทร, เพชร) is kept.
                    let r = w.bare_run(k);
                    let mut p = k;
                    for _ in 0..r {
                        p = w.skip_tones(p + 1);
                    }
                    let at_end = p >= n;
                    let short = matches!(w.at(j), Some('ั' | 'ิ' | 'ึ' | 'ุ' | '็'))
                        || (lead == Some('เ') && vowel == "e");
                    match r {
                        1 => true,
                        2 if at_end => {
                            short && w.at(w.skip_tones(k + 1)) == Some('ร') && stop_before_r(f)
                        }
                        2 => true,
                        3 if at_end => short,
                        _ => r % 3 == 1,
                    }
                };
                if take {
                    out.push_str(final_sound(f));
                    i = k + 1;
                    // A trailing ร after a final is silent (เพชร, สมุทร, จักร).
                    if w.at(i) == Some('ร')
                        && !w.owns_vowel(i)
                        && w.bare_run(i) == 1
                        && stop_before_r(f)
                    {
                        i += 1;
                    }
                }
            }
        }
    }
    out
}

/// Finals followed by a silent ร (เพชร, สมุทร, จักร, บุตร).
fn stop_before_r(f: char) -> bool {
    matches!(f, 'ก' | 'ช' | 'ด' | 'ต' | 'ท' | 'ฏ' | 'ฎ')
}

/// Whether the syllable at `start` was read with an inherent `o` (CoC).
fn ini_bare(w: &Word, start: usize) -> bool {
    !w.owns_vowel(start)
}

/// Romanizer with an optional lexicon of words whose reading the rules get
/// wrong (compounds with linking vowels, names, loanwords).
#[derive(Debug, Clone, Default)]
pub struct Romanizer {
    lexicon: HashMap<String, String>,
}

impl Romanizer {
    /// Rules only.
    pub fn new() -> Self {
        Self::default()
    }

    /// Reads `thai<TAB>romanization` lines (`#` starts a comment line).
    pub fn with_lexicon(text: &str) -> Self {
        let lexicon = text
            .lines()
            .filter(|l| !l.starts_with('#'))
            .filter_map(|l| l.split_once('\t'))
            .map(|(t, r)| (t.trim().to_string(), r.trim().to_string()))
            .filter(|(t, r)| !t.is_empty() && !r.is_empty())
            .collect();
        Romanizer { lexicon }
    }

    /// Number of lexicon entries.
    pub fn lexicon_len(&self) -> usize {
        self.lexicon.len()
    }

    /// Romanizes one word: the lexicon entry if there is one, else the rules.
    pub fn word(&self, word: &str) -> String {
        match self.lexicon.get(word) {
            Some(r) => r.clone(),
            None => romanize(word),
        }
    }

    /// Whether `word` is in the lexicon.
    pub fn knows(&self, word: &str) -> bool {
        self.lexicon.contains_key(word)
    }
}

/// Romanizes `text` (RTGS). Runs of Thai letters are read as one word each;
/// segment first (e.g. with `Tokenizer`) and use [`romanize_words`] for
/// word-separated output. Thai digits become ASCII digits, `ๆ` repeats the
/// previous word, other characters are kept.
pub fn romanize(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut word = String::new();
    let mut last_word = String::new();
    let flush = |word: &mut String, out: &mut String, last: &mut String| {
        if !word.is_empty() {
            let r = romanize_thai_word(word);
            out.push_str(&r);
            *last = r;
            word.clear();
        }
    };
    for c in text.chars() {
        if ('\u{0E01}'..='\u{0E4E}').contains(&c) && c != 'ๆ' && c != '\u{0E3F}' {
            word.push(c);
            continue;
        }
        flush(&mut word, &mut out, &mut last_word);
        match c {
            'ๆ' => {
                if !last_word.is_empty() {
                    out.push(' ');
                    out.push_str(&last_word);
                }
            }
            '\u{0E50}'..='\u{0E59}' => {
                out.push(char::from(b'0' + (c as u32 - 0x0E50) as u8));
            }
            _ => out.push(c),
        }
    }
    flush(&mut word, &mut out, &mut last_word);
    out
}

/// Romanizes each word and joins them with spaces, skipping whitespace tokens.
pub fn romanize_words<S: AsRef<str>>(words: &[S]) -> String {
    let mut parts: Vec<String> = Vec::new();
    for w in words {
        let w = w.as_ref();
        if w.trim().is_empty() {
            continue;
        }
        if w == "ๆ" {
            if let Some(prev) = parts.last().cloned() {
                parts.push(prev);
            }
            continue;
        }
        parts.push(romanize(w));
    }
    parts.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn common_words() {
        for (th, en) in [
            ("สวัสดี", "sawatdi"),
            ("ขอบคุณ", "khopkhun"),
            ("ภาษา", "phasa"),
            ("ไทย", "thai"),
            ("ประเทศ", "prathet"),
            ("เชียงใหม่", "chiangmai"),
            ("เรือ", "ruea"),
            ("ถนน", "thanon"),
            ("คน", "khon"),
            ("รถไฟ", "rotfai"),
            ("สมชาย", "somchai"),
            ("ควาย", "khwai"),
            ("สวย", "suai"),
            ("เลย", "loei"),
            ("จริง", "ching"),
            ("ทราย", "sai"),
            ("หนังสือ", "nangsue"),
            ("อยู่", "yu"),
            ("จันทร์", "chan"),
            ("เพชร", "phet"),
            ("ธรรม", "tham"),
            ("แมว", "maeo"),
            ("ร้อย", "roi"),
            ("อังกฤษ", "angkrit"),
            ("น้ำ", "nam"),
            ("สกลนคร", "sakonnakhon"),
        ] {
            assert_eq!(romanize(th), en, "{th}");
        }
    }

    #[test]
    fn lexicon_overrides_rules() {
        let r = Romanizer::with_lexicon("# comment\nราชบุรี\tratchaburi\n");
        assert_eq!(r.lexicon_len(), 1);
        assert_eq!(r.word("ราชบุรี"), "ratchaburi");
        assert_eq!(r.word("ถนน"), "thanon");
    }

    #[test]
    fn leading_vowel_over_two_consonants_and_silent_letters() {
        for (th, en) in [
            ("เจริญ", "charoen"),
            ("เฉลิม", "chaloem"),
            ("เกษม", "kasem"),
            ("ฤทธิ์", "rit"),
            ("กาญจน์", "kan"),
            ("พงษ์", "phong"),
            ("วรรณ", "wan"),
            ("จตุพร", "chatuphon"),
        ] {
            assert_eq!(romanize(th), en, "{th}");
        }
    }

    #[test]
    fn digits_repeat_mark_and_other_text() {
        assert_eq!(romanize("๒๕๖๙"), "2569");
        assert_eq!(romanize("ABC 12"), "ABC 12");
        assert_eq!(romanize_words(&["เด็ก", " ", "ๆ"]), "dek dek");
        assert_eq!(romanize_words(&["ภาษา", "ไทย"]), "phasa thai");
    }
}
