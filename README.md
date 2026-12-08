# thai-nlp (Pure Rust, Zero-Dependency)

A **100% Pure Rust (`std` only)** Thai Natural Language Processing engine built with **zero external crates** — designed for minimal binary size (~467 KB release binary), fast compilation, memory safety, and high-throughput CPU execution.

## Workspace Architecture

- **`thai-nlp-dict`**: Compact flat arena-based `Trie` (`Vec<TrieNode>` + hybrid linear/binary child search) with embedded starter Thai dictionary (`1,952` words) and external dictionary file loading (`Trie::from_file`).
- **`thai-nlp-core`**: Core NLP modules with zero panics (`.unwrap()`/`.expect()`-free library code) and UTF-8 safety:
  - `normalizer`: Zero-copy (`Cow<'a, str>`) Thai Unicode normalizer (`เ+เ -> แ`, `นิคหิต+า -> ำ`, canonical vowel/tone reordering, zero-width stripping).
  - `tcc`: Zero-copy Thai Character Cluster (TCC) state machine (`TccIter`).
  - `tokenizer`: `newmm` word segmenter (DAG + BFS under TCC constraints) with OOV fallback and zero-regex FSM for URLs, numbers, English, and emoji.
  - `stopwords`: `include_str!` + sorted-slice $O(\log m)$ binary search stopwords filter.
  - `sent_tokenize`: Zero-copy rule-based Thai sentence segmentation protecting abbreviations (`พ.ศ.`, `ดร.`), decimals, and URLs.
  - `soundex`: Thai Soundex **LK82** phonetic encoder.
  - `pos_tagger`: Pure Rust **Averaged Perceptron** POS tagger using zero-allocation FNV-1a 64-bit feature hashing and compact binary model serialization (`save_to_file` / `load_from_file`).
  - `eval`: Span-level Precision, Recall, and F1-Score evaluator.
- **`thai-nlp-cli`**: Zero-dependency CLI tool for tokenization, sentence splitting, Soundex, F1 evaluation, and `std::time::Instant` benchmarks.

## Quick Start

```bash
# Run all unit tests (38 tests)
cargo test --workspace

# Build optimized release binary (~467 KB)
cargo build --release -p thai-nlp-cli

# Tokenize, remove stopwords, and POS-tag
./target/release/thai-nlp-cli tokenize "ดร.สมชายพัฒนาซอฟต์แวร์ภาษาไทยที่ https://rust-lang.org ราคา 1,250.50 บาท เเบบเร็วมากครับ 🚀"

# Sentence segmentation
./target/release/thai-nlp-cli sent "สวัสดีครับ วันนี้อากาศดีมาก  พรุ่งนี้ฝนจะตกไหม? เยี่ยมมาก!"

# Thai Soundex LK82
./target/release/thai-nlp-cli soundex จันทร์

# F1 evaluation & custom benchmark
./target/release/thai-nlp-cli eval
./target/release/thai-nlp-cli bench
```

## Benchmark Summary

Measured on the same CPU and same `6,904`-byte (`2,424`-char) Thai corpus using the same `62,106`-word dictionary (`words_th.txt`):

| Engine | Dict Load | Throughput | Avg Latency | Speedup vs Python `newmm` |
| :--- | ---: | ---: | ---: | ---: |
| **`thai-nlp-core` (Pure Rust)** | **22.55 ms** | **52.66 MB/s (~19.4M chars/s)** | **0.12 ms (125 µs)** | **21.4×** |
| `nlpo3` (Rust + Python binding) | 86.04 ms | 14.16 MB/s (~5.2M chars/s) | 0.46 ms (464 µs) | 5.8× |
| `PyThaiNLP newmm` (Python) | 295.02 ms | 2.46 MB/s (~905K chars/s) | 2.68 ms (2,677 µs) | 1.0× |
| `OpenThai 2.0 NLP Core Lite` (ONNX) | 302.45 ms | 0.15 MB/s (~56.4K chars/s) | 43.00 ms | 0.06× |

## License

MIT
