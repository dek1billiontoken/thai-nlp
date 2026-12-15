# thai-nlp (Pure Rust, Zero-Dependency)

A **100% Pure Rust (`std` only)** Thai Natural Language Processing engine & CLI built with **zero external crates** — ~510 KB standalone binary, ~19.4M chars/sec throughput, and built-in **Thai Regional Dialect** support (Isan, Northern, Southern).

## Results against OpenThai2.0-NLP-Core-Lite

All numbers come from the benchmarks' own scorers. Core-Lite numbers are copied from its published tables, not rerun.
Every model was trained only on data that may be used commercially.

| task (benchmark) | thai-nlp | Core-Lite | | runs in this crate |
|---|---:|---:|---|---|
| sentence segmentation (12 sets, boundary F1) | **81.7** | 78.6 | win | yes, `sent` ([details](#sentence-segmentation)) |
| named entities (ThaiNER v2.2, entity F1) | **89.95** | 84.67 | win | yes, `ner-bert` ([details](#named-entities-with-a-transformer-ner-bert)) |
| word segmentation (7 sets, word F1) | **85.78** (Rust model); 86.28 (Python ensemble of 3) | 85.65 | win | yes, `seg-bert` ([model](https://huggingface.co/JonusNattapong/thai-nlp-seg-large), [details](#word-segmentation-with-a-transformer-seg-bert)) |
| POS (TUD/PUD/TDT, raw UPOS F1) | 74.73 | 74.7 | tie (inside Core-Lite's rounding) | not yet |
| dependencies (raw LAS F1) | 52.79 | **52.8** | behind by 0.01 | not yet |
| clause segmentation (boundary F1) | **71.41** | 70.8 | win | not yet |
| constituency | | 79.4 | not comparable | |

- POS, dependencies and clauses are the self-trained Python ensemble of look 3 ([results](bench/joint/RESULTS.md), the third and last disclosed test-set look). They win on UD Thai-TUD but lose on PUD and TDT.
- Constituency needs iApp's unpublished tree converter.
- The test sets of the joint model were scored three times, and every look is disclosed in
  [`bench/joint/RESULTS.md`](bench/joint/RESULTS.md).

Thai embeddings live in the companion project [thai-embed-rs](https://github.com/dek1billiontoken/thai-embed-rs).
Its static model `JonusNattapong/thai-embed-static-512` scores 52.92 on all 15 tasks of MTEB(tha, v1). On the 14 tasks
that every static model has, it scores 54.1, against 51.6 for bekko-static-embedding-v1. It has been submitted to the
MTEB leaderboard.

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

### More commands

```bash
thai-nlp spell "ผมชอบโทรศัพมาก"        # โทรศัพ @15 -> โทรศัพท์, ...
thai-nlp num 2011021                   # สองล้านหนึ่งหมื่นหนึ่งพันยี่สิบเอ็ด
thai-nlp baht 1,250.50                 # หนึ่งพันสองร้อยห้าสิบบาทห้าสิบสตางค์
thai-nlp romanize "ฉันอยากไปเที่ยวเชียงใหม่"  # chan yak pai thiao chiangmai (RTGS)
thai-nlp date "วันที่ 8 ธ.ค. 2569"       # วันอังคารที่ 8 ธันวาคม พ.ศ. 2569 (2026-12-08)

# Segment a file line by line (e.g. for thai-embed-rs: thai-embed train seg.txt m.temb --unit word)
thai-nlp segment < raw.txt > seg.txt

# Train / evaluate models on CoNLL-U and use them
thai-nlp seg-train train.conllu seg.model 10
thai-nlp pos-train train.conllu pos.model 10
thai-nlp pos-eval pos.model test.conllu
THAI_NLP_SEG_MODEL=seg.model THAI_NLP_POS_MODEL=pos.model thai-nlp tokenize "..."
```

A learned segmenter trained only on openly licensed corpora (UD Thai-TUD, UD Thai-PUD,
VISTEC-TP-TH-2021; CC BY-SA, commercial use allowed) is on Hugging Face:
[JonusNattapong/thai-nlp-segmenter](https://huggingface.co/JonusNattapong/thai-nlp-segmenter).
It has three **styles**, one per corpus convention: `tud` (default), `pud` and `vistec` (social
media); pick one with `--style` or `THAI_NLP_SEG_STYLE`:

```bash
THAI_NLP_SEG_MODEL=segmenter.model thai-nlp segment --style vistec < posts.txt
# train your own: one style per corpus
thai-nlp seg-train "tud=tud.conllu,pud=pud.conllu,vistec=vistec.conllu" seg.model 10 22
```

| test set (word F1, unseen text) | newmm | PUD-only model | multi-style model |
|---|---:|---:|---:|
| UD Thai-PUD, 5-fold CV (`pud`) | 0.678 | 0.937 | **0.954** |
| UD Thai-TUD test (`tud`) | 0.693 | 0.814 | **0.906** |
| VISTEC-TP-TH-2021 test (`vistec`) | 0.743 | 0.791 | **0.929** |
| wisesight1000 (`tud`, other domain) | 0.738 | 0.806 | **0.841** |
| BEST-2010 held-out (`tud`, other convention) | 0.690 | 0.823 | **0.850** |

Steps in `bench/README.md` ("Multi-style segmenter").

## Sentence segmentation

`thai-nlp sent` splits with rules by default. `THAI_NLP_SENT_MODEL` points it at a learned model:
a fine-tuned transformer that runs on the pure Rust encoder (`thai-nlp-core/src/bert.rs`, 8-bit
weights, all CPU threads), or the small linear model (`SentenceSegmenter`, `thai-nlp sent-train`).
Both also split text written without spaces (chat, speech recognition):

```bash
THAI_NLP_SENT_MODEL=sentence-q8.model thai-nlp sent "สวัสดีครับ วันนี้อากาศดีมาก ผมจะไปเที่ยวทะเล คุณจะไปด้วยไหม"
# [1] สวัสดีครับ วันนี้อากาศดีมาก  [2] ผมจะไปเที่ยวทะเล  [3] คุณจะไปด้วยไหม
```

The transformer reads subword tokens, and a token can join the end of one word to the start of the
next (`แต่ง|บ` in `แต่งบ`, "but the budget"), so it can end a sentence inside a word. With
`THAI_NLP_SEG_BERT_MODEL` set as well, a sentence ends only where a `seg-bert` word ends:

```bash
THAI_NLP_SENT_MODEL=sentence-q8.model THAI_NLP_SEG_BERT_MODEL=thai-nlp-seg-large.q8.model \
  thai-nlp sent "…ภายในเดือนหน้าแต่งบยังไม่อนุมัติเลยต้องรอบอร์ดก่อนนะครับ"
# without the word segmenter: […เดือนหน้าแต่ง] [บยังไม่อนุมัติ…]; with it: no sentence ends inside a word
```

`thai-nlp sent --lines` treats every input line as a document of its own and prints one line per
document (`--json`: one JSON object per line).

Boundary F1 on the sentence part of
[OpenThai2.0-NLP-Core-Benchmark](https://huggingface.co/datasets/iapp/OpenThai2.0-NLP-Core-Benchmark),
all 12 sets (ALT, PUD, sukity, OPUS-100; mean of the four per condition). Thresholds were chosen on
development sets only (ALT validation, UD Thai-TUD dev, OPUS-100 validation) before the test sets
were scored:

| system | size | mean of 12 | as written | no spaces | no spaces or punctuation (ASR) |
|---|---:|---:|---:|---:|---:|
| thai-nlp-sent-large (e5-large fine-tune) | 397 MB | **81.7** | **84.4** | **81.1** | **79.7** |
| thai-nlp-sent-base (e5-base, distilled) | 138 MB | 79.1 | 83.7 | 77.4 | 76.2 |
| OpenThai2.0-NLP-Core-Lite (their table) | 31 MB | 78.6 | 84.2 | 76.6 | 75.1 |
| thai-nlp-sent-small (e5-small, distilled) | 46 MB | 77.3 | 82.7 | 75.3 | 73.9 |
| thai-nlp linear model (ALT, PUD, sukity only) | | | 65.2 | 48.0 | 46.0 |
| thai-nlp rules (`sent_tokenize`; ALT, PUD, sukity only) | | | 13.3 | 4.1 | 0.0 |

On our hand-written hard cases (`bench/hard/`: chat, speech, meetings, mixed Thai–English, medical
notes), Core-Lite splits informal text without spaces better (boundary F1 82.4 vs our 72.8): our
model misses boundaries after particles when no space follows.

The transformer models are the Hugging Face repositories `JonusNattapong/thai-nlp-sent-large`,
`JonusNattapong/thai-nlp-sent-base` and `JonusNattapong/thai-nlp-sent-small` (public, CC BY-SA 4.0):
`sentence-q8.model` for this crate, the PyTorch checkpoint beside it. On a 4-core CPU the base model
splits about 700 Thai characters per second, the large one about 160 and the small one about 3,300;
the small one trades 1.3 F1 below Core Lite for that speed. Training data is open and commercially usable: UD Thai-TUD train, ALT train,
scb-mt-en-th-2020, Tatoeba, Thai Wikipedia, wisesight-sentiment, synthetic documents written by
Qwen3-8B and (base) FineWeb-2 Thai labelled by the large model; documents that share text with the
benchmark's test sentences were removed. Steps and scripts: `bench/README.md` ("Sentence
segmentation") and `bench/sentence/gpu/`.

## Named entities with a transformer (`ner-bert`)

`thai-nlp ner-bert` tags every subword piece of a fine-tuned XLM-R token-classification model
(33 BIO labels over 16 types: PERSON, ORGANIZATION, LOCATION, DATE, TIME, MONEY, FACILITY, URL,
PERCENT, LEN, AGO, LAW, PHONE, EMAIL, ZIP, TEMPERATURE) on the same pure Rust encoder as `sent`.
A BIO-constrained Viterbi search runs over the piece log-probabilities, the piece spans become
character spans, and their edges are snapped so that a span never starts on a Thai combining mark
or ends right before one. Last, an entity's edges lose what ThaiNER never annotates
(`trim_edges`): whitespace, a leading dash, an opening bracket or quote whose closing half is not in
the entity (and the reverse at the end), and a leading `ใน` / `ของ` (`ในประเทศไทย` → `ประเทศไทย`;
`ในหลวง` keeps its `ใน`). With several models that share the XLM-R tokenizer the piece
probabilities are averaged first. Only the first 254 tokens of a text are tagged (one 256-token
input, as in training). The perceptron `ner` command is unchanged.

```bash
# a Hugging Face XLMRobertaForTokenClassification directory -> one model file (--q8: about 630 MB, f32: 2.2 GB)
thai-nlp bert-import ner-model-dir ner.q8.model --ner --label-names labels.json --q8
# labels.json: ["O","B-PERSON","I-PERSON",...] (not needed when config.json has real id2label names)

THAI_NLP_NER_BERT_MODEL=ner.q8.model thai-nlp ner-bert --json "นายกแคนาดาระบุ การจับรองประธานหัวเหว่ยเป็นไปตามกระบวนการ"
# [{"label":"LOCATION","text":"แคนาดา","start":4,"end":10},{"label":"ORGANIZATION","text":"หัวเหว่ย","start":30,"end":38}]
# several models (averaged): THAI_NLP_NER_BERT_MODEL=a.model:b.model:c.model, or --model a.model:b.model
# one text per line: thai-nlp ner-bert --json --file lines.txt   (or `-` for stdin): one JSON array per line
```

`start` / `end` count characters. Without `--json` each entity is a line `label<TAB>text<TAB>start<TAB>end`.

Entity F1 on ThaiNER v2.2 (our own ensemble of three XLM-R-large / multilingual-E5-large
fine-tunes, scored with the benchmark's scorer; Core-Lite numbers are the benchmark's published
ones):

| system | All | Not in train | Three types |
|---|---:|---:|---:|
| thai-nlp transformer ensemble of 3, edges trimmed | **89.95** | **89.80** | **91.43** |
| thai-nlp transformer ensemble of 3, before trimming | 88.60 | 88.46 | 90.61 |
| OpenThai2.0-NLP-Core-Lite | 84.67 | 84.81 | 86.33 |

The edge trimming came from an error count on the ThaiNER validation set (dev F1 87.55 → 90.12;
102 entities changed, none from right to wrong); in the training data no entity starts with `(`,
`ของ` or a dash, and only `ในหลวง` starts with `ใน`. The test set was then scored a second time with
the same ensemble outputs plus the trimming: this is the second disclosed look at the NER test set
(the first gave 88.60). The Python mirror of `trim_edges` and both results are in `bench/ner/`.

The Rust output matches the PyTorch reference (float32, same decoding) on the first 300 ThaiNER
v2.2 validation texts: identical entity sets for 300 / 300 texts with f32 weights and 297 / 300
with 8-bit weights (entity F1 of Rust against PyTorch 100.0 / 99.6). A single large model reads
about 300 Thai characters per second on a 4-core CPU (texts are spread over the cores; an ensemble
of three is about three times slower and needs about 2.2 GB of memory per model).

## Word segmentation with a transformer (`seg-bert`)

`thai-nlp seg-bert` segments with the word-segmentation part of the joint model in `bench/joint/`, a
multilingual-E5-large fine-tune. It runs on the same pure Rust encoder as `sent` and `ner-bert`:
- every subword piece's hidden state goes to its characters;
- a character embedding and a position-in-piece embedding are added;
- a one-layer BiLSTM reads the characters;
- one boundary logit per segmentation convention comes out.

`--convention` picks or mixes the conventions it was trained on:

| name | convention |
|---|---|
| `tud` | UD Thai-TUD |
| `vistec` | VISTEC-TP-TH-2021 |
| `ws` | Wisesight |
| `khm` | khammoon |
| `short` (default) | tud 0.6 + ws 0.4 |
| `long` | vistec |
| `minimal` | khm |
| `a:0.5,b:0.5` | your own mix |

The 8-bit model is on Hugging Face:
[JonusNattapong/thai-nlp-seg-large](https://huggingface.co/JonusNattapong/thai-nlp-seg-large)
(`thai-nlp-seg-large.q8.model`, about 650 MB).

```bash
# a directory written by bench/joint/export_seg.py -> one model file (--q8: about 650 MB, f32: 2.3 GB)
thai-nlp bert-import seg-export-dir seg.q8.model --seg --q8

THAI_NLP_SEG_BERT_MODEL=seg.q8.model thai-nlp seg-bert "ฉันกินข้าวที่บ้านกับครอบครัว"
# ฉัน|กิน|ข้าว|ที่|บ้าน|กับ|ครอบครัว
# --json: [{"text":"ฉัน","start":0,"end":3},...]; --file f or - : one text per line; several --model are averaged
```

Word F1 on [OpenThai2.0-WordSeg-Benchmark](https://huggingface.co/datasets/iapp/OpenThai2.0-WordSeg-Benchmark),
with one fixed convention (`short`) for every set, scored with the benchmark's own scorer:

| system | mean of 7 | tud | pud | ws160 | vistec | bestdd | orchidndd | khm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| thai-nlp `seg-bert` (E5-large, PyTorch reference) | **85.78** | 88.70 | **86.18** | **88.58** | 86.46 | 86.65 | 77.51 | **86.40** |
| OpenThai2.0-NLP-Core-Lite (`short`, their table) | 85.65 | **90.3** | 84.7 | 88.3 | **87.9** | **87.0** | **79.1** | 82.3 |

These are the PyTorch model's test scores. The Rust port with f32 weights gives the same words on all 305 development
lines it was checked on, the 8-bit model on 299 of 305. On four of the test sets the 8-bit model scores within 0.11
of PyTorch (tud 88.65, ws160 88.47, orchidndd 77.55, pud 86.21); these runs only measured the rounding. The training data may all be used commercially:
- UD Thai-TUD (CC BY-SA 4.0);
- VISTEC-TP-TH-2021 train (CC BY-SA 3.0);
- Wisesight-1000 (CC0);
- the CC BY-SA 4.0 rows of khammoon.

BEST, ORCHID and LST20 were not used, so the BEST and ORCHID sets are out of domain. On 4 CPU cores the model segments
about 290 Thai characters per second. Details and every test-set look: [`bench/joint/RESULTS.md`](bench/joint/RESULTS.md).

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


## Romanization (RTGS)

`romanize` / `thai-nlp romanize`: rule-based Royal Institute (RTGS) transcription, plus an
optional exception lexicon (`--lexicon words.tsv`, or `THAI_NLP_ROMAN_LEXICON`; TSV `thai<TAB>roman`)
for words whose reading the spelling does not show (linking vowels such as ราชบุรี *ratchaburi*,
irregular words, names). The CLI segments text first, looks each word up in the lexicon, and
splits a compound into two dictionary words when their readings join to the same result.

Exact match after removing spaces:

| set | thai-nlp rules | thai-nlp + lexicon | PyThaiNLP `royin` |
|---|---:|---:|---:|
| 149 common words (`bench/romanize`, self-made) | **96.0%** | | 82.6% |
| 77 province names (official RTGS, self-made list) | **72.7%** | | 44.2% |
| 3,000 held-out pairs of [thai-romanization-dataset](https://huggingface.co/datasets/pythainlp/thai-romanization-dataset) (mostly names) | 57.3% | **89.6%** | 36.6% |

The held-out pairs are words the lexicon was not built from (split by CRC32 of the word). The
lexicon is published separately because its source is CC BY-SA 3.0:
[JonusNattapong/thai-romanization-lexicon](https://huggingface.co/datasets/JonusNattapong/thai-romanization-lexicon).
Run the small sets with `python bench/romanize/bench.py` (PyThaiNLP installed).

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

## License

MIT. `thai-nlp-dict/data/words_th_full.txt` includes PyThaiNLP's word list (CC0-1.0); see `thai-nlp-dict/data/LICENSE-words_th.md`.
