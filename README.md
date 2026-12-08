# thai-nlp (Pure Rust, Zero-Dependency)

A **100% Pure Rust (`std` only)** Thai Natural Language Processing engine built with **zero external crates** — designed for minimal binary size (~507 KB release binary), fast compilation, memory safety, high-throughput CPU execution, and **Thai Regional Dialect** support (Isan, Northern, Southern).

## Workspace Architecture

- **`thai-nlp-dict`**: Compact flat arena-based `Trie` (`Vec<TrieNode>` + hybrid linear/binary child search) with embedded starter Central Thai dictionary (`1,952` words), opt-in regional dialect lexicons (`Dialect::Isan`, `Dialect::Northern`, `Dialect::Southern`), and external dictionary loading (`Trie::from_file`).
- **`thai-nlp-core`**: Core NLP modules with zero panics (`.unwrap()`/`.expect()`-free library code) and UTF-8 safety:
  - `normalizer`: Zero-copy (`Cow<'a, str>`) Thai Unicode normalizer (`เ+เ -> แ`, `นิคหิต+า -> ำ`, canonical vowel/tone reordering, zero-width stripping).
  - `tcc`: Zero-copy Thai Character Cluster (TCC) state machine (`TccIter`).
  - `tokenizer`: `newmm` word segmenter (DAG + BFS under TCC constraints) with OOV fallback, `Tokenizer::with_dialects(...)`, and zero-regex FSM for URLs, numbers, English, and emoji.
  - `dialect`: Regional Thai dialect detector (`DetectedDialect`: Central / Isan / Northern / Southern) and $O(\log m)$ binary-search dialect-to-Central-Thai normalizer.
  - `stopwords`: `include_str!` + sorted-slice $O(\log m)$ binary search stopwords filter.
  - `sent_tokenize`: Zero-copy rule-based Thai sentence segmentation protecting abbreviations (`พ.ศ.`, `ดร.`), decimals, and URLs.
  - `soundex`: Thai Soundex **LK82** phonetic encoder.
  - `pos_tagger`: Pure Rust **Averaged Perceptron** POS tagger using zero-allocation FNV-1a 64-bit feature hashing and compact binary model serialization (`save_to_file` / `load_from_file`).
  - `eval`: Span-level Precision, Recall, and F1-Score evaluator.
- **`thai-nlp-cli`**: Zero-dependency CLI tool with `stdin` pipe support (`-`) for tokenization, sentence splitting, Soundex, regional dialect analysis, F1 evaluation, and `std::time::Instant` benchmarks.

## Quick Start

```bash
# Run all unit tests (44 tests)
cargo test --workspace

# Build optimized release binary (~507 KB)
cargo build --release -p thai-nlp-cli

# Tokenize, remove stopwords, and POS-tag (direct text or stdin via `-`)
./target/release/thai-nlp-cli tokenize "ดร.สมชายพัฒนาซอฟต์แวร์ภาษาไทยที่ https://rust-lang.org ราคา 1,250.50 บาท เเบบเร็วมากครับ 🚀"
echo "สวัสดีครับ วันนี้อากาศดีมาก" | ./target/release/thai-nlp-cli tokenize -

# Sentence segmentation
./target/release/thai-nlp-cli sent "สวัสดีครับ วันนี้อากาศดีมาก  พรุ่งนี้ฝนจะตกไหม? เยี่ยมมาก!"

# Thai Soundex LK82
./target/release/thai-nlp-cli soundex จันทร์

# Regional dialect detection & normalization to Central Thai (Isan / Northern / Southern)
./target/release/thai-nlp-cli dialect "ข่อยบ่ฮู้ว่าเจ้าเฮ็ดหยัง แซ่บหลายเด้อ"
./target/release/thai-nlp-cli dialect "เปิ้นไปแอ่วกาด กิ๋นข้าวลำแต้ๆ เน้อ"
./target/release/thai-nlp-cli dialect "โหม๋เราไปหลาด หรอยจังฮู้ อย่าขี้หกต๊ะ"

# F1 evaluation & custom benchmark
./target/release/thai-nlp-cli eval
./target/release/thai-nlp-cli bench
```

## Head-to-Head Benchmark Summary

Measured on the same CPU and same `6,904`-byte (`2,424`-char) Thai corpus using the same `62,106`-word dictionary (`words_th.txt`):

| Engine | Dict Load | Throughput | Avg Latency | Speedup vs Python `newmm` |
| :--- | ---: | ---: | ---: | ---: |
| **`thai-nlp-core` (Pure Rust)** | **22.55 ms** | **52.66 MB/s (~19.4M chars/s)** | **0.12 ms (125 µs)** | **21.4×** |
| `nlpo3` (Rust + Python binding) | 86.04 ms | 14.16 MB/s (~5.2M chars/s) | 0.46 ms (464 µs) | 5.8× |
| `PyThaiNLP newmm` (Python) | 295.02 ms | 2.46 MB/s (~905K chars/s) | 2.68 ms (2,677 µs) | 1.0× |
| `OpenThai 2.0 NLP Core Lite` (ONNX) | 302.45 ms | 0.15 MB/s (~56.4K chars/s) | 43.00 ms | 0.06× |

### Regional Dialect Comparison (Southern Thai Example)

Input: `โหม๋เราไปหลาด หรอยจังฮู้ อย่าขี้หกต๊ะ`

| Engine | Tokenization Output | Dialect Detect & Central Normalization |
| :--- | :--- | :--- |
| **`thai-nlp-core` (Ours)** | `โหม๋เรา \| ไปหลาด \| หรอยจังฮู้ \| อย่า \| ขี้หก \| ต๊ะ` | **ภาษาใต้** -> `พวกเราไปตลาด อร่อยมาก อย่าโกหกเถอะ` |
| `OpenThai 2.0 NLP Core Lite` | `โหม๋ \| เรา \| ไป \| หลาด \| หรอย \| จัง \| ฮู้ \| อย่า \| ขี้ \| หก \| ต๊ะ` | — |
| `PyThaiNLP newmm` / `nlpo3` | `โห \| ม๋ \| เรา \| ไป \| หลา \| ด \| หรอย \| จัง \| ฮู้ \| อย่า \| ขี้ \| หก \| ต๊ะ` | — |

## License

MIT
