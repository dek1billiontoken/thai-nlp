//! Thai regional dialect detection and dialect-to-Central-Thai normalization
//! for Isan (อีสาน), Northern / Kham Mueang (เหนือ), and Southern (ใต้).

use std::fmt;

use thai_nlp_dict::Dialect;

use crate::normalizer::normalize;
use crate::tokenizer::Tokenizer;

/// Detected dialect classification for a Thai text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DetectedDialect {
    /// Standard Central Thai (ภาษากลาง)
    Central,
    /// Northeastern Thai (ภาษาอีสาน)
    Isan,
    /// Northern Thai / Kham Mueang (ภาษาเหนือ)
    Northern,
    /// Southern Thai (ภาษาใต้)
    Southern,
}

impl DetectedDialect {
    /// Returns the Thai display name.
    #[must_use]
    pub const fn thai_name(self) -> &'static str {
        match self {
            Self::Central => "ภาษากลาง",
            Self::Isan => "ภาษาอีสาน",
            Self::Northern => "ภาษาเหนือ (คำเมือง)",
            Self::Southern => "ภาษาใต้",
        }
    }

    /// Converts to `Option<Dialect>` (`None` for Central Thai).
    #[must_use]
    pub const fn as_regional(self) -> Option<Dialect> {
        match self {
            Self::Central => None,
            Self::Isan => Some(Dialect::Isan),
            Self::Northern => Some(Dialect::Northern),
            Self::Southern => Some(Dialect::Southern),
        }
    }
}

impl fmt::Display for DetectedDialect {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.thai_name())
    }
}

/// Lexical marker scores for each regional dialect.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DialectScores {
    /// Weighted marker score for Isan.
    pub isan: u32,
    /// Weighted marker score for Northern Thai.
    pub northern: u32,
    /// Weighted marker score for Southern Thai.
    pub southern: u32,
}

/// Detailed result from [`DialectAnalyzer::detect`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DialectReport {
    /// Winning dialect classification (`Central` if no dialect markers matched).
    pub detected: DetectedDialect,
    /// Raw weighted scores per region.
    pub scores: DialectScores,
    /// Dialect marker tokens found in the input text.
    pub matched_markers: Vec<(String, Dialect)>,
}

/// A lexical entry mapping a dialect token to Central Thai with a detection weight.
#[derive(Debug, Clone, Copy)]
struct DialectEntry {
    word: &'static str,
    central: &'static str,
    /// Detection weight: `3` = region-exclusive strong marker, `1` = shared across regions.
    weight: u32,
}

// IMPORTANT: Every table below is kept strictly sorted by `word` (UTF-8 byte order)
// for O(log m) binary search with zero heap allocations.

const ISAN_LEXICON: &[DialectEntry] = &[
    DialectEntry {
        word: "ขี้ตั๋ว",
        central: "โกหก",
        weight: 3,
    },
    DialectEntry {
        word: "ขี้เดียด",
        central: "รังเกียจ",
        weight: 3,
    },
    DialectEntry {
        word: "ข่อย",
        central: "ฉัน",
        weight: 3,
    },
    DialectEntry {
        word: "คัก",
        central: "มาก",
        weight: 3,
    },
    DialectEntry {
        word: "คักหลาย",
        central: "มากจริงๆ",
        weight: 3,
    },
    DialectEntry {
        word: "คิดฮอด",
        central: "คิดถึง",
        weight: 3,
    },
    DialectEntry {
        word: "คึด",
        central: "คิด",
        weight: 3,
    },
    DialectEntry {
        word: "คึดฮอด",
        central: "คิดถึง",
        weight: 3,
    },
    DialectEntry {
        word: "จังซั่น",
        central: "อย่างนั้น",
        weight: 3,
    },
    DialectEntry {
        word: "จังซี้",
        central: "อย่างนี้",
        weight: 3,
    },
    DialectEntry {
        word: "จั่งซั่น",
        central: "อย่างนั้น",
        weight: 3,
    },
    DialectEntry {
        word: "จั่งซี้",
        central: "อย่างนี้",
        weight: 3,
    },
    DialectEntry {
        word: "จั่งได๋",
        central: "อย่างไร",
        weight: 3,
    },
    DialectEntry {
        word: "จั๊ก",
        central: "ไม่รู้",
        weight: 3,
    },
    DialectEntry {
        word: "จั๋งได๋",
        central: "อย่างไร",
        weight: 3,
    },
    DialectEntry {
        word: "ซำบายดี",
        central: "สบายดี",
        weight: 3,
    },
    DialectEntry {
        word: "ซุม",
        central: "พวก",
        weight: 3,
    },
    DialectEntry {
        word: "ซ่อย",
        central: "ช่วย",
        weight: 3,
    },
    DialectEntry {
        word: "ตะเว็น",
        central: "ดวงอาทิตย์",
        weight: 3,
    },
    DialectEntry {
        word: "ตั๋ว",
        central: "โกหก",
        weight: 2,
    },
    DialectEntry {
        word: "บักนัด",
        central: "สับปะรด",
        weight: 3,
    },
    DialectEntry {
        word: "บักหุ่ง",
        central: "มะละกอ",
        weight: 3,
    },
    DialectEntry {
        word: "บ่",
        central: "ไม่",
        weight: 2,
    },
    DialectEntry {
        word: "บ่มี",
        central: "ไม่มี",
        weight: 3,
    },
    DialectEntry {
        word: "บ่ฮู้",
        central: "ไม่รู้",
        weight: 3,
    },
    DialectEntry {
        word: "บ่เป็นหยัง",
        central: "ไม่เป็นไร",
        weight: 3,
    },
    DialectEntry {
        word: "บ่แม่น",
        central: "ไม่ใช่",
        weight: 3,
    },
    DialectEntry {
        word: "ปานได๋",
        central: "เท่าไหร่",
        weight: 3,
    },
    DialectEntry {
        word: "ผู้บ่าว",
        central: "ชายหนุ่ม",
        weight: 3,
    },
    DialectEntry {
        word: "ผู้สาว",
        central: "หญิงสาว",
        weight: 3,
    },
    DialectEntry {
        word: "พ่อใหญ่",
        central: "คุณตา",
        weight: 3,
    },
    DialectEntry {
        word: "ฟ้าว",
        central: "รีบ",
        weight: 3,
    },
    DialectEntry {
        word: "มื้อนี้",
        central: "วันนี้",
        weight: 3,
    },
    DialectEntry {
        word: "มื้ออื่น",
        central: "พรุ่งนี้",
        weight: 3,
    },
    DialectEntry {
        word: "ม่วน",
        central: "สนุก",
        weight: 1,
    },
    DialectEntry {
        word: "ม่วนหลาย",
        central: "สนุกมาก",
        weight: 3,
    },
    DialectEntry {
        word: "ยามแลง",
        central: "ตอนเย็น",
        weight: 3,
    },
    DialectEntry {
        word: "ย่าง",
        central: "เดิน",
        weight: 2,
    },
    DialectEntry {
        word: "ย่าน",
        central: "กลัว",
        weight: 3,
    },
    DialectEntry {
        word: "หม่อง",
        central: "ที่",
        weight: 3,
    },
    DialectEntry {
        word: "หม่องนี้",
        central: "ที่นี่",
        weight: 3,
    },
    DialectEntry {
        word: "หยัง",
        central: "อะไร",
        weight: 2,
    },
    DialectEntry {
        word: "หลูโตน",
        central: "น่าสงสาร",
        weight: 3,
    },
    DialectEntry {
        word: "อิพ่อ",
        central: "พ่อ",
        weight: 3,
    },
    DialectEntry {
        word: "อิหล่า",
        central: "ลูกสาวคนเล็ก",
        weight: 3,
    },
    DialectEntry {
        word: "อิแม่",
        central: "แม่",
        weight: 3,
    },
    DialectEntry {
        word: "อีหลี",
        central: "จริงๆ",
        weight: 3,
    },
    DialectEntry {
        word: "อุกอั่ง",
        central: "กลุ้มใจ",
        weight: 3,
    },
    DialectEntry {
        word: "อ้าย",
        central: "พี่ชาย",
        weight: 1,
    },
    DialectEntry {
        word: "ฮอด",
        central: "ถึง",
        weight: 3,
    },
    DialectEntry {
        word: "ฮัก",
        central: "รัก",
        weight: 1,
    },
    DialectEntry {
        word: "ฮู้",
        central: "รู้",
        weight: 1,
    },
    DialectEntry {
        word: "เด้",
        central: "นะ",
        weight: 3,
    },
    DialectEntry {
        word: "เด้อ",
        central: "นะ",
        weight: 3,
    },
    DialectEntry {
        word: "เทื่อ",
        central: "ครั้ง",
        weight: 3,
    },
    DialectEntry {
        word: "เบิ่ง",
        central: "ดู",
        weight: 3,
    },
    DialectEntry {
        word: "เว่า",
        central: "พูด",
        weight: 3,
    },
    DialectEntry {
        word: "เว้า",
        central: "พูด",
        weight: 3,
    },
    DialectEntry {
        word: "เอิ้น",
        central: "เรียก",
        weight: 3,
    },
    DialectEntry {
        word: "เอื้อย",
        central: "พี่สาว",
        weight: 3,
    },
    DialectEntry {
        word: "เฮ็ด",
        central: "ทำ",
        weight: 3,
    },
    DialectEntry {
        word: "เฮ็ดหยัง",
        central: "ทำอะไร",
        weight: 3,
    },
    DialectEntry {
        word: "เฮ็ดเวียก",
        central: "ทำงาน",
        weight: 3,
    },
    DialectEntry {
        word: "แซ่บ",
        central: "อร่อย",
        weight: 3,
    },
    DialectEntry {
        word: "แซ่บหลาย",
        central: "อร่อยมาก",
        weight: 3,
    },
    DialectEntry {
        word: "แนม",
        central: "มอง",
        weight: 3,
    },
    DialectEntry {
        word: "แม่ใหญ่",
        central: "คุณยาย",
        weight: 3,
    },
    DialectEntry {
        word: "แล่น",
        central: "วิ่ง",
        weight: 3,
    },
    DialectEntry {
        word: "ไปไส",
        central: "ไปไหน",
        weight: 3,
    },
];

const NORTHERN_LEXICON: &[DialectEntry] = &[
    DialectEntry {
        word: "กั๋ว",
        central: "กลัว",
        weight: 3,
    },
    DialectEntry {
        word: "กาด",
        central: "ตลาด",
        weight: 3,
    },
    DialectEntry {
        word: "กำเมือง",
        central: "ภาษาเหนือ",
        weight: 3,
    },
    DialectEntry {
        word: "กิ๋น",
        central: "กิน",
        weight: 3,
    },
    DialectEntry {
        word: "กิ๋นข้าว",
        central: "กินข้าว",
        weight: 3,
    },
    DialectEntry {
        word: "กึ๊ดเติง",
        central: "คิดถึง",
        weight: 3,
    },
    DialectEntry {
        word: "กึ๊ดเติงหา",
        central: "คิดถึง",
        weight: 3,
    },
    DialectEntry {
        word: "ขะใจ๋",
        central: "รีบ",
        weight: 3,
    },
    DialectEntry {
        word: "ขี้ค้าน",
        central: "ขี้เกียจ",
        weight: 3,
    },
    DialectEntry {
        word: "ขี้จุ๊",
        central: "โกหก",
        weight: 3,
    },
    DialectEntry {
        word: "ง่าว",
        central: "โง่",
        weight: 3,
    },
    DialectEntry {
        word: "จะใด",
        central: "อย่างไร",
        weight: 3,
    },
    DialectEntry {
        word: "จ้วย",
        central: "ช่วย",
        weight: 3,
    },
    DialectEntry {
        word: "จ๊าดนัก",
        central: "มากจริงๆ",
        weight: 3,
    },
    DialectEntry {
        word: "ตี้ไหน",
        central: "ที่ไหน",
        weight: 3,
    },
    DialectEntry {
        word: "ต๊ะวา",
        central: "เมื่อวาน",
        weight: 3,
    },
    DialectEntry {
        word: "บะเดี่ยว",
        central: "เดี๋ยวนี้",
        weight: 3,
    },
    DialectEntry {
        word: "บ่า",
        central: "ไม่",
        weight: 3,
    },
    DialectEntry {
        word: "บ่ามี",
        central: "ไม่มี",
        weight: 3,
    },
    DialectEntry {
        word: "บ่าฮู้",
        central: "ไม่รู้",
        weight: 3,
    },
    DialectEntry {
        word: "บ่าเดี่ยว",
        central: "เดี๋ยวนี้",
        weight: 3,
    },
    DialectEntry {
        word: "บ่าใจ้",
        central: "ไม่ใช่",
        weight: 3,
    },
    DialectEntry {
        word: "ปิ๊ก",
        central: "กลับ",
        weight: 3,
    },
    DialectEntry {
        word: "ปิ๊กบ้าน",
        central: "กลับบ้าน",
        weight: 3,
    },
    DialectEntry {
        word: "ปี้",
        central: "พี่",
        weight: 3,
    },
    DialectEntry {
        word: "ปี้น้อง",
        central: "พี่น้อง",
        weight: 3,
    },
    DialectEntry {
        word: "ป้อจาย",
        central: "ผู้ชาย",
        weight: 3,
    },
    DialectEntry {
        word: "ป้ออุ้ย",
        central: "คุณตา",
        weight: 3,
    },
    DialectEntry {
        word: "ผ่อ",
        central: "ดู",
        weight: 3,
    },
    DialectEntry {
        word: "ม่วน",
        central: "สนุก",
        weight: 1,
    },
    DialectEntry {
        word: "ม่วนงัน",
        central: "สนุกสนาน",
        weight: 3,
    },
    DialectEntry {
        word: "ม่วนใจ๋",
        central: "สบายใจ",
        weight: 3,
    },
    DialectEntry {
        word: "ยะ",
        central: "ทำ",
        weight: 3,
    },
    DialectEntry {
        word: "ยะก๋าน",
        central: "ทำงาน",
        weight: 3,
    },
    DialectEntry {
        word: "ยะหยัง",
        central: "ทำอะไร",
        weight: 3,
    },
    DialectEntry {
        word: "ยะใด",
        central: "อย่างไร",
        weight: 3,
    },
    DialectEntry {
        word: "ละอ่อน",
        central: "เด็ก",
        weight: 3,
    },
    DialectEntry {
        word: "ลำ",
        central: "อร่อย",
        weight: 2,
    },
    DialectEntry {
        word: "ลำแต้",
        central: "อร่อยจริง",
        weight: 3,
    },
    DialectEntry {
        word: "ลำแต้ๆ",
        central: "อร่อยมากๆ",
        weight: 3,
    },
    DialectEntry {
        word: "ล่น",
        central: "วิ่ง",
        weight: 3,
    },
    DialectEntry {
        word: "วันพูก",
        central: "พรุ่งนี้",
        weight: 3,
    },
    DialectEntry {
        word: "หัน",
        central: "เห็น",
        weight: 2,
    },
    DialectEntry {
        word: "อิด",
        central: "เหนื่อย",
        weight: 3,
    },
    DialectEntry {
        word: "อุ้ย",
        central: "คุณตาคุณยาย",
        weight: 3,
    },
    DialectEntry {
        word: "อู้",
        central: "พูด",
        weight: 3,
    },
    DialectEntry {
        word: "อู้กำเมือง",
        central: "พูดภาษาเหนือ",
        weight: 3,
    },
    DialectEntry {
        word: "อ้าย",
        central: "พี่ชาย",
        weight: 1,
    },
    DialectEntry {
        word: "ฮัก",
        central: "รัก",
        weight: 1,
    },
    DialectEntry {
        word: "ฮู้",
        central: "รู้",
        weight: 1,
    },
    DialectEntry {
        word: "เตียว",
        central: "เดิน",
        weight: 3,
    },
    DialectEntry {
        word: "เน้อ",
        central: "นะ",
        weight: 3,
    },
    DialectEntry {
        word: "เปิ้น",
        central: "เขา",
        weight: 3,
    },
    DialectEntry {
        word: "เมิน",
        central: "นาน",
        weight: 3,
    },
    DialectEntry {
        word: "เฮือน",
        central: "บ้าน",
        weight: 3,
    },
    DialectEntry {
        word: "แต้ๆ",
        central: "จริงๆ",
        weight: 3,
    },
    DialectEntry {
        word: "แต๊ๆ",
        central: "จริงๆ",
        weight: 3,
    },
    DialectEntry {
        word: "แม่ญิง",
        central: "ผู้หญิง",
        weight: 3,
    },
    DialectEntry {
        word: "แม่อุ้ย",
        central: "คุณยาย",
        weight: 3,
    },
    DialectEntry {
        word: "แอ่ว",
        central: "เที่ยว",
        weight: 3,
    },
    DialectEntry {
        word: "ไค่",
        central: "อยาก",
        weight: 3,
    },
    DialectEntry {
        word: "ไค่หัน",
        central: "อยากเห็น",
        weight: 3,
    },
    DialectEntry {
        word: "ไค่ได้",
        central: "อยากได้",
        weight: 3,
    },
    DialectEntry {
        word: "ไปแอ่ว",
        central: "ไปเที่ยว",
        weight: 3,
    },
];

const SOUTHERN_LEXICON: &[DialectEntry] = &[
    DialectEntry {
        word: "ขี้คร้าน",
        central: "ขี้เกียจ",
        weight: 3,
    },
    DialectEntry {
        word: "ขี้หก",
        central: "โกหก",
        weight: 3,
    },
    DialectEntry {
        word: "จังฮู้",
        central: "มาก",
        weight: 3,
    },
    DialectEntry {
        word: "ฉาด",
        central: "มาก",
        weight: 3,
    },
    DialectEntry {
        word: "ฉาน",
        central: "ฉัน",
        weight: 3,
    },
    DialectEntry {
        word: "ตอเช้า",
        central: "พรุ่งนี้",
        weight: 3,
    },
    DialectEntry {
        word: "ต๊ะ",
        central: "เถอะ",
        weight: 3,
    },
    DialectEntry {
        word: "ทำพรือ",
        central: "ทำอย่างไร",
        weight: 3,
    },
    DialectEntry {
        word: "ทำไซร้",
        central: "ทำไม",
        weight: 3,
    },
    DialectEntry {
        word: "นะนิ",
        central: "นะ",
        weight: 3,
    },
    DialectEntry {
        word: "บาย",
        central: "สบาย",
        weight: 3,
    },
    DialectEntry {
        word: "บายใจ",
        central: "สบายใจ",
        weight: 3,
    },
    DialectEntry {
        word: "พรือ",
        central: "อย่างไร",
        weight: 3,
    },
    DialectEntry {
        word: "พันพรือ",
        central: "อย่างไร",
        weight: 3,
    },
    DialectEntry {
        word: "พี่บ่าว",
        central: "พี่ชาย",
        weight: 3,
    },
    DialectEntry {
        word: "ม่าย",
        central: "ไม่",
        weight: 3,
    },
    DialectEntry {
        word: "ยิก",
        central: "วิ่งไล่",
        weight: 3,
    },
    DialectEntry {
        word: "หนัด",
        central: "มาก",
        weight: 3,
    },
    DialectEntry {
        word: "หนัดเหนียน",
        central: "มากจริงๆ",
        weight: 3,
    },
    DialectEntry {
        word: "หนุก",
        central: "สนุก",
        weight: 3,
    },
    DialectEntry {
        word: "หนุกหนาน",
        central: "สนุกสนาน",
        weight: 3,
    },
    DialectEntry {
        word: "หม้าย",
        central: "ไม่มี",
        weight: 3,
    },
    DialectEntry {
        word: "หรอย",
        central: "อร่อย",
        weight: 3,
    },
    DialectEntry {
        word: "หรอยจังฮู้",
        central: "อร่อยมาก",
        weight: 3,
    },
    DialectEntry {
        word: "หรอยแรง",
        central: "อร่อยมาก",
        weight: 3,
    },
    DialectEntry {
        word: "หลบ",
        central: "กลับ",
        weight: 2,
    },
    DialectEntry {
        word: "หลบบ้าน",
        central: "กลับบ้าน",
        weight: 3,
    },
    DialectEntry {
        word: "หลาด",
        central: "ตลาด",
        weight: 3,
    },
    DialectEntry {
        word: "หวันเย็น",
        central: "ตอนเย็น",
        weight: 3,
    },
    DialectEntry {
        word: "อย่างแรง",
        central: "มาก",
        weight: 2,
    },
    DialectEntry {
        word: "เข็ด",
        central: "ปวดเมื่อย",
        weight: 2,
    },
    DialectEntry {
        word: "เข็ดเอว",
        central: "ปวดเอว",
        weight: 3,
    },
    DialectEntry {
        word: "เคียด",
        central: "โกรธ",
        weight: 3,
    },
    DialectEntry {
        word: "เนือย",
        central: "หิว",
        weight: 3,
    },
    DialectEntry {
        word: "เบอะ",
        central: "เถอะ",
        weight: 3,
    },
    DialectEntry {
        word: "เมื่อวา",
        central: "เมื่อวาน",
        weight: 3,
    },
    DialectEntry {
        word: "เหอ",
        central: "หรือ",
        weight: 2,
    },
    DialectEntry {
        word: "แล",
        central: "ดู",
        weight: 2,
    },
    DialectEntry {
        word: "แลต๊ะ",
        central: "ดูสิ",
        weight: 3,
    },
    DialectEntry {
        word: "แหลง",
        central: "พูด",
        weight: 3,
    },
    DialectEntry {
        word: "แหลงกลาง",
        central: "พูดภาษากลาง",
        weight: 3,
    },
    DialectEntry {
        word: "แหลงใต้",
        central: "พูดภาษาใต้",
        weight: 3,
    },
    DialectEntry {
        word: "โหม๋",
        central: "พวก",
        weight: 3,
    },
    DialectEntry {
        word: "โหม๋เรา",
        central: "พวกเรา",
        weight: 3,
    },
    DialectEntry {
        word: "ไซร้",
        central: "ทำไม",
        weight: 3,
    },
    DialectEntry {
        word: "ไปหลาด",
        central: "ไปตลาด",
        weight: 3,
    },
    DialectEntry {
        word: "ไม่ช่าย",
        central: "ไม่ใช่",
        weight: 3,
    },
    DialectEntry {
        word: "ไหร",
        central: "อะไร",
        weight: 3,
    },
    DialectEntry {
        word: "ไอ้ไหร",
        central: "อะไร",
        weight: 3,
    },
];

#[inline]
fn lexicon_for(dialect: Dialect) -> &'static [DialectEntry] {
    match dialect {
        Dialect::Isan => ISAN_LEXICON,
        Dialect::Northern => NORTHERN_LEXICON,
        Dialect::Southern => SOUTHERN_LEXICON,
    }
}

/// Looks up a single dialect token in the sorted static lexicon using O(log m) binary search.
#[inline]
fn lookup_entry(dialect: Dialect, token: &str) -> Option<&'static DialectEntry> {
    let table = lexicon_for(dialect);
    table
        .binary_search_by_key(&token, |e| e.word)
        .ok()
        .and_then(|idx| table.get(idx))
}

/// Looks up the Central Thai equivalent of a regional dialect word (`None` if not mapped).
#[must_use]
pub fn lookup_central(dialect: Dialect, word: &str) -> Option<&'static str> {
    lookup_entry(dialect, word).map(|e| e.central)
}

/// Analyzer for Thai regional dialect tokenization, detection, and normalization to Central Thai.
#[derive(Debug, Clone)]
pub struct DialectAnalyzer {
    tokenizer: Tokenizer,
}

impl Default for DialectAnalyzer {
    fn default() -> Self {
        Self::new()
    }
}

impl DialectAnalyzer {
    /// Creates a `DialectAnalyzer` with Central Thai + Isan + Northern + Southern lexicons loaded.
    #[must_use]
    pub fn new() -> Self {
        Self {
            tokenizer: Tokenizer::with_dialects(&Dialect::ALL),
        }
    }

    /// Returns a reference to the dialect-aware [`Tokenizer`].
    #[must_use]
    pub const fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Detects the most likely Thai dialect of `text` using weighted lexical marker scoring.
    #[must_use]
    pub fn detect(&self, text: &str) -> DialectReport {
        let norm = normalize(text);
        let tokens = self.tokenizer.tokenize_normalized(norm.as_ref(), false);

        let mut scores = DialectScores::default();
        let mut matched_markers = Vec::new();

        for tok in tokens {
            if let Some(entry) = lookup_entry(Dialect::Isan, tok) {
                scores.isan += entry.weight;
                matched_markers.push((tok.to_owned(), Dialect::Isan));
            }
            if let Some(entry) = lookup_entry(Dialect::Northern, tok) {
                scores.northern += entry.weight;
                matched_markers.push((tok.to_owned(), Dialect::Northern));
            }
            if let Some(entry) = lookup_entry(Dialect::Southern, tok) {
                scores.southern += entry.weight;
                matched_markers.push((tok.to_owned(), Dialect::Southern));
            }
        }

        let max_score = scores.isan.max(scores.northern).max(scores.southern);
        let detected = if max_score == 0 {
            DetectedDialect::Central
        } else if scores.isan == max_score
            && scores.isan >= scores.northern
            && scores.isan >= scores.southern
        {
            DetectedDialect::Isan
        } else if scores.northern == max_score && scores.northern >= scores.southern {
            DetectedDialect::Northern
        } else {
            DetectedDialect::Southern
        };

        DialectReport {
            detected,
            scores,
            matched_markers,
        }
    }

    /// Translates tokens from a specific regional `dialect` into Central Thai equivalents,
    /// preserving whitespace, punctuation, URLs, and unmapped words.
    #[must_use]
    pub fn to_central(&self, text: &str, dialect: Dialect) -> String {
        let norm = normalize(text);
        let tokens = self.tokenizer.tokenize_normalized(norm.as_ref(), true);

        let mut out = String::with_capacity(norm.len());
        for tok in tokens {
            if let Some(central) = lookup_central(dialect, tok) {
                out.push_str(central);
            } else {
                out.push_str(tok);
            }
        }
        out
    }

    /// Automatically detects the dialect and normalizes regional words to Central Thai.
    /// Returns the normalized original text unchanged if detected as Central Thai.
    #[must_use]
    pub fn to_central_auto(&self, text: &str) -> (DialectReport, String) {
        let report = self.detect(text);
        let translated = match report.detected.as_regional() {
            Some(dialect) => self.to_central(text, dialect),
            None => normalize(text).into_owned(),
        };
        (report, translated)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_dialect_lexicons_are_strictly_sorted() {
        for dialect in Dialect::ALL {
            let table = lexicon_for(dialect);
            assert!(
                table.windows(2).all(|w| w[0].word < w[1].word),
                "lexicon for {:?} is not strictly sorted",
                dialect
            );
        }
    }

    #[test]
    fn detects_and_translates_isan_text() {
        let analyzer = DialectAnalyzer::new();
        let (report, central) = analyzer.to_central_auto("ข่อยบ่ฮู้ว่าเจ้าเฮ็ดหยัง แซ่บหลายเด้อ");
        assert_eq!(report.detected, DetectedDialect::Isan);
        assert!(report.scores.isan > report.scores.northern);
        assert_eq!(central, "ฉันไม่รู้ว่าเจ้าทำอะไร อร่อยมากนะ");
    }

    #[test]
    fn detects_and_translates_northern_text() {
        let analyzer = DialectAnalyzer::new();
        let (report, central) = analyzer.to_central_auto("เปิ้นไปแอ่วกาด กิ๋นข้าวลำแต้ๆ เน้อ");
        assert_eq!(report.detected, DetectedDialect::Northern);
        assert_eq!(central, "เขาไปเที่ยวตลาด กินข้าวอร่อยมากๆ นะ");
    }

    #[test]
    fn detects_and_translates_southern_text() {
        let analyzer = DialectAnalyzer::new();
        let (report, central) = analyzer.to_central_auto("โหม๋เราไปหลาด หรอยจังฮู้ อย่าขี้หกต๊ะ");
        assert_eq!(report.detected, DetectedDialect::Southern);
        assert_eq!(central, "พวกเราไปตลาด อร่อยมาก อย่าโกหกเถอะ");
    }

    #[test]
    fn leaves_central_thai_and_empty_text_unchanged() {
        let analyzer = DialectAnalyzer::new();
        let (empty_report, empty_out) = analyzer.to_central_auto("");
        assert_eq!(empty_report.detected, DetectedDialect::Central);
        assert_eq!(empty_out, "");

        let (central_report, central_out) =
            analyzer.to_central_auto("วันนี้ไปทำงานที่กรุงเทพมหานครครับ https://rust-lang.org 🚀");
        assert_eq!(central_report.detected, DetectedDialect::Central);
        assert_eq!(
            central_out,
            "วันนี้ไปทำงานที่กรุงเทพมหานครครับ https://rust-lang.org 🚀"
        );
    }
}
