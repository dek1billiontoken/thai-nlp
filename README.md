# thai-nlp (Pure Rust, Zero-Dependency)

A **100% Pure Rust (`std` only)** Thai Natural Language Processing engine & CLI built with **zero external crates** — ~510 KB standalone binary, ~19.4M chars/sec throughput, and built-in **Thai Regional Dialect** support (Isan, Northern, Southern).

## Easy Installation

### Option 1: One-line Installer (Linux x86_64 / macOS ARM64, no Rust required)
```bash
curl -fsSL https://raw.githubusercontent.com/dek1billiontoken/thai-nlp/main/install.sh | sh
```

### Option 2: Install via Cargo (Any OS)
```bash
cargo install --git https://github.com/dek1billiontoken/thai-nlp thai-nlp-cli
```

### Option 3: Use as a Rust Library (`Cargo.toml`)
```toml
[dependencies]
thai-nlp-core = { git = "https://github.com/dek1billiontoken/thai-nlp" }
thai-nlp-dict = { git = "https://github.com/dek1billiontoken/thai-nlp" }
```

## Production CLI Examples

```bash
# 1. Tokenize + Normalize + Stopwords + POS Tagging
thai-nlp tokenize "ดร.สมชายพัฒนาซอฟต์แวร์ภาษาไทยที่ https://rust-lang.org ราคา 1,250.50 บาท เเบบเร็วมากครับ 🚀"

# 2. Machine-readable JSON output + stdin piping (works with jq / Python / Node.js)
echo "ฉันกินข้าวที่บ้าน" | thai-nlp tokenize --json -

# 3. Custom external dictionary (e.g., 60,000+ word list) or regional dialects
thai-nlp tokenize --dict words_th.txt --file article.txt --json
thai-nlp tokenize --dialect "ข่อยบ่ฮู้ว่าเจ้าเฮ็ดหยัง แซ่บหลายเด้อ"

# 4. Regional dialect detection & normalization to Central Thai (Isan / Northern / Southern)
thai-nlp dialect "ข่อยบ่ฮู้ว่าเจ้าเฮ็ดหยัง แซ่บหลายเด้อ"
thai-nlp dialect "เปิ้นไปแอ่วกาด กิ๋นข้าวลำแต้ๆ เน้อ"
thai-nlp dialect --json "โหม๋เราไปหลาด หรอยจังฮู้ อย่าขี้หกต๊ะ"

# 5. Sentence segmentation & Thai Soundex LK82
thai-nlp sent --json "สวัสดีครับ วันนี้อากาศดีมาก  พรุ่งนี้ฝนจะตกไหม? เยี่ยมมาก!"
thai-nlp soundex จันทร์

# 6. F1 Evaluation & Built-in Benchmark (std::time::Instant)
thai-nlp eval
thai-nlp bench
```

## Workspace Architecture

- **`thai-nlp-dict`**: Flat arena-based `Trie` (`Vec<TrieNode>` + hybrid linear/binary search), embedded starter Thai lexicon (`1,952` words), opt-in regional dialect lexicons (`Dialect::Isan`, `Dialect::Northern`, `Dialect::Southern`), and `Trie::from_file`.
- **`thai-nlp-core`**: Zero-panic, UTF-8 safe NLP modules (`normalizer`, `tcc`, `tokenizer`, `dialect`, `stopwords`, `sent_tokenize`, `soundex`, `pos_tagger` with zero-alloc FNV-1a feature hashing & binary save/load, and `eval`).
- **`thai-nlp-cli`**: Standalone `thai-nlp` binary (~510 KB) with `--json`, `--file`, `--dict`, `--dialect`, and `stdin` support.

## Head-to-Head Benchmark Summary

Measured on the same CPU and same `6,904`-byte (`2,424`-char) Thai corpus using the same `62,106`-word dictionary (`words_th.txt`):

| Engine | Dict Load | Throughput | Avg Latency | Speedup vs Python `newmm` |
| :--- | ---: | ---: | ---: | ---: |
| **`thai-nlp-core` (Pure Rust)** | **22.55 ms** | **52.66 MB/s (~19.4M chars/s)** | **0.12 ms (125 µs)** | **21.4×** |
| `nlpo3` (Rust + Python binding) | 86.04 ms | 14.16 MB/s (~5.2M chars/s) | 0.46 ms (464 µs) | 5.8× |
| `PyThaiNLP newmm` (Python) | 295.02 ms | 2.46 MB/s (~905K chars/s) | 2.68 ms (2,677 µs) | 1.0× |
| `OpenThai 2.0 NLP Core Lite` (ONNX) | 302.45 ms | 0.15 MB/s (~56.4K chars/s) | 43.00 ms | 0.06× |

## License

MIT
