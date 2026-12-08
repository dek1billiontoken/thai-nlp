# thai-nlp (Pure Rust, Zero-Dependency)

A **100% Pure Rust (`std` only)** Thai Natural Language Processing engine built with **zero external crates** — designed for minimal binary size (~2.1 MB release binary with the full 62k-word dictionary; ~0.5 MB with `--no-default-features` on `thai-nlp-dict`), fast compilation, memory safety, high-throughput CPU execution, and **Thai Regional Dialect** support (Isan, Northern, Southern).

## Workspace Architecture

- **`thai-nlp-dict`**: Compact flat arena-based `Trie` (`Vec<TrieNode>` + hybrid linear/binary child search) with an embedded full Central Thai dictionary (`62,122` words: PyThaiNLP `words_th.txt`, CC0-1.0, merged with our starter list; the `full-dict` feature, on by default — turn it off for the `1,952`-word starter list), `Trie::fuzzy_search` (Levenshtein, pruned trie walk), opt-in regional dialect lexicons (`Dialect::Isan`, `Dialect::Northern`, `Dialect::Southern`), and external dictionary loading (`Trie::from_file`).
- **`thai-nlp-core`**: Core NLP modules with zero panics (`.unwrap()`/`.expect()`-free library code) and UTF-8 safety:
  - `normalizer`: Zero-copy (`Cow<'a, str>`) Thai Unicode normalizer (`เ+เ -> แ`, `นิคหิต+า -> ำ`, canonical vowel/tone reordering, zero-width stripping).
  - `tcc`: Zero-copy Thai Character Cluster (TCC) state machine (`TccIter`).
  - `tokenizer`: `newmm` word segmenter (DAG + BFS under TCC constraints) with OOV fallback (an unknown word is not split at a dictionary word inside it, e.g. `ฟรุ้งฟริ้ง`), `Tokenizer::with_dialects(...)`, and zero-regex FSM for URLs, numbers, English, and emoji.
  - `dialect`: Regional Thai dialect detector (`DetectedDialect`: Central / Isan / Northern / Southern) and $O(\log m)$ binary-search dialect-to-Central-Thai normalizer.
  - `stopwords`: `include_str!` + sorted-slice $O(\log m)$ binary search stopwords filter.
  - `sent_tokenize`: Zero-copy rule-based Thai sentence segmentation protecting abbreviations (`พ.ศ.`, `ดร.`), decimals, and URLs.
  - `soundex`: Thai Soundex **LK82** phonetic encoder.
  - `pos_tagger`: Pure Rust **Averaged Perceptron** POS tagger using zero-allocation FNV-1a 64-bit feature hashing and compact binary model serialization (`save_to_file` / `load_from_file`), CoNLL-U training (`parse_conllu`, UD UPOS mapped to the 12-tag set) and accuracy scoring. The built-in model is a small demo; train a real one with `pos-train` (on UD Thai-PUD, 800/200 sentence split: **90.7%** held-out token accuracy). No trained model is shipped because the public Thai corpora are share-alike or non-commercial.
  - `segmenter`: learned word segmenter (character-level Averaged Perceptron over TCC boundaries, dictionary + `newmm` features, hard rules for non-Thai spans), sparse binary model, CoNLL-U gold reader (`parse_conllu_words`).
  - `spell`: `SpellChecker` — unknown-word detection in running text with ranked suggestions (`โทรศัพ` → `โทรศัพท์`), joining split misspellings with their neighbours.
  - `numbers`: Thai ↔ Arabic digits, `num_to_thaiword` / `thaiword_to_num` (`ยี่สิบเอ็ด`, `หนึ่งล้านเอ็ด`), `bahttext` (cheque-style amounts from text, no float rounding).
  - `thaidate`: พ.ศ. ↔ ค.ศ., Thai month/weekday names, `format_thai_date`, `parse_thai_date` (`วันที่ 8 ธ.ค. 2569`, Thai digits, 2-digit years).
  - `eval`: Span-level Precision, Recall, and F1-Score evaluator.
- **`thai-nlp-cli`**: Zero-dependency CLI tool with `stdin` pipe support (`-`) for tokenization, sentence splitting, Soundex, regional dialect analysis, F1 evaluation, and `std::time::Instant` benchmarks.

## Quick Start

```bash
# Run all unit tests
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

# Spelling, numbers, baht, dates
./target/release/thai-nlp-cli spell "ผมชอบโทรศัพมาก"       # โทรศัพ @15 -> โทรศัพท์, ...
./target/release/thai-nlp-cli num 2011021                  # สองล้านหนึ่งหมื่นหนึ่งพันยี่สิบเอ็ด
./target/release/thai-nlp-cli num ยี่สิบเอ็ดล้าน              # 21000000
./target/release/thai-nlp-cli baht 1,250.50                # หนึ่งพันสองร้อยห้าสิบบาทห้าสิบสตางค์
./target/release/thai-nlp-cli date "วันที่ 8 ธ.ค. 2569"      # วันอังคารที่ 8 ธันวาคม พ.ศ. 2569 (2026-12-08)

# Train / evaluate a POS model on CoNLL-U and use it
./target/release/thai-nlp-cli pos-train train.conllu thai.model 10
./target/release/thai-nlp-cli pos-eval thai.model test.conllu
THAI_NLP_POS_MODEL=thai.model ./target/release/thai-nlp-cli tokenize "..."

# F1 evaluation & custom benchmark
./target/release/thai-nlp-cli eval
./target/release/thai-nlp-cli bench
```

## Accuracy and speed vs other engines (reproducible)

UD Thai-PUD (1,000 sentences, 22k words), same machine; full table and steps in `bench/README.md`:

| engine | word F1 | boundary F1 | throughput | load | peak RSS |
|---|---:|---:|---:|---:|---:|
| **thai-nlp** | 0.678 | 0.872 | **21.5 MB/s** | **17 ms** | **19 MB** |
| nlpo3 | 0.679 | 0.874 | 9.7 MB/s | 88 ms | 84 MB |
| PyThaiNLP newmm | 0.679 | 0.874 | 2.35 MB/s | 347 ms | 90 MB |
| PyThaiNLP AttaCut (neural) | **0.850** | **0.946** | 0.13 MB/s | 1,170 ms | |

thai-nlp matches newmm's accuracy at ~9x its speed; a neural segmenter is far more accurate on this corpus.

**Learned segmenter** (`Segmenter`, `thai-nlp-cli seg-train`): a character-level Averaged Perceptron with dictionary and `newmm` features, trained in under a minute. Held-out results (`bench/README.md`):

| test | thai-nlp-learned | AttaCut | DeepCut | newmm |
|---|---:|---:|---:|---:|
| BEST-2010 held-out files, word F1 | 0.969 | 0.961 | **0.976**¹ | 0.686 |
| UD Thai-PUD, trained on BEST (cross-corpus), word F1 | **0.860** | 0.850 | 0.849 | 0.679 |
| speed (chars/s) | **~1.9M** | ~65k | ~1k | ~0.9M |

¹ DeepCut on a 1-in-10 sample of the held-out lines (it runs at ~1.3k chars/s); on that sample thai-nlp-learned scores 0.969 and AttaCut 0.960.

So it beats AttaCut on both corpora and runs about 29x faster than it. DeepCut is still more accurate on BEST, its own training corpus, but it is about 1,360x slower and loses on text from outside BEST (PUD). BEST is CC BY-NC-SA and PUD is CC BY-SA, so no model ships with the repo: run `seg-train`, then set `THAI_NLP_SEG_MODEL=<file>` to make `tokenize` use it.

## Earlier benchmark (corpus not in the repo)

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

MIT. `thai-nlp-dict/data/words_th_full.txt` includes PyThaiNLP's word list (CC0-1.0); see `thai-nlp-dict/data/LICENSE-words_th.md`.
