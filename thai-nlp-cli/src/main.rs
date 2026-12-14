//! Zero-dependency CLI (`thai-nlp`) for Thai NLP tokenization, regional dialect analysis,
//! JSON piping, evaluation, and `std::time::Instant` benchmarks.

use std::env;
use std::fs;
use std::io::{self, BufRead, Read, Write};
use std::process;
use std::time::Instant;

use thai_nlp_core::{
    bahttext, evaluate_corpus, format_thai_date, lk82, normalize, num_to_thaiword, parse_conllu,
    parse_conllu_words, parse_ner_tsv, parse_sentence_docs, parse_thai_date, sent_tokenize,
    tcc_iter, thai_digits_to_arabic, thaiword_to_num, Bert, BertTrainConfig, ClusterTable,
    CnnConfig, DetectedDialect, Dialect, DialectAnalyzer, NerBert, NerEnsemble, NerTagger,
    PosTagger, Romanizer, SegBert, SegEnsemble, Segmenter, SentenceBert, SentenceNet,
    SentenceSegmenter, SpellChecker, Stopwords, Tokenizer, TrainConfig, Unigram,
};
use thai_nlp_dict::Trie;

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_usage() {
    println!("thai-nlp v{VERSION} (Pure Rust, Zero-Dependency)");
    println!();
    println!("USAGE:");
    println!("  thai-nlp <COMMAND> [OPTIONS] [TEXT | -]");
    println!();
    println!("COMMANDS:");
    println!(
        "  tokenize <text | ->                Normalize, segment, filter stopwords, and POS-tag"
    );
    println!("  sent <text | ->                    Split text into Thai sentences");
    println!(
        "    [--lines]                        One document per input line, one result line each"
    );
    println!("  soundex <word>                     Compute Thai Soundex LK82 code");
    println!("  dialect <text | ->                 Detect regional dialect (Isan/Northern/Southern) & translate");
    println!("  eval                               Run F1-Score segmentation evaluation");
    println!("  bench                              Run built-in std::time::Instant benchmark");
    println!(
        "  bench-corpus <dict> <text> [iters] Benchmark newmm on external dictionary & text file"
    );
    println!("  segment [--sep S] [--style N] < in.txt  Segment stdin line by line, words joined by S (default space),");
    println!("                                     e.g. for `thai-embed train` (thai-embed-rs)");
    println!("  spell <text | ->                   Report unknown words with suggestions");
    println!("  num <number | thai words>          Number <-> Thai words (21 <-> ยี่สิบเอ็ด)");
    println!("  baht <amount>                      Baht amount in words (1250.50)");
    println!(
        "  date <thai date>                   Parse a Thai date (8 ธ.ค. 2569) and print it in full"
    );
    println!("  pos-train <train.conllu> <out.model> [epochs]     Train the POS tagger on CoNLL-U");
    println!("  pos-eval <model> <test.conllu>     POS tagging accuracy on CoNLL-U");
    println!("  sent-train <docs.tsv> <out.model> [epochs] [log2 buckets, 20] [--clusters c.tsv] [--threshold T]");
    println!("                                     Train sentence segmentation:");
    println!(
        "                                     one document per line, sentences separated by tabs"
    );
    println!(
        "  sent-train-nn <docs.tsv> <out.model> [--epochs 5] [--dim 64] [--layers 7] [--lr 0.002]"
    );
    println!("                [--pos-weight 1] [--threshold 0] [--window 0] [--max-len 1024] [--chars-only]");
    println!("                [--partial paras.tsv]  (documents as tab-separated paragraphs whose");
    println!(
        "                                     sentence ends are known only at paragraph ends)"
    );
    println!("                                     Train the neural sentence model (character CNN; reads");
    println!(
        "                                     dictionary word boundaries unless --chars-only)"
    );
    println!("  bert-import <hf_dir> <out.model> [--labels 1] [--keep corpus.txt] [--q8]");
    println!("                                     Import a Hugging Face BERT / XLM-R checkpoint (safetensors,");
    println!(
        "                                     tokenizer.json); --keep: only pieces the corpus uses"
    );
    println!(
        "                                     [--sentence [--threshold t] [--window n]]: save a"
    );
    println!(
        "                                     checkpoint fine-tuned for sentence ends (classifier"
    );
    println!("                                     head) as a sentence model for `sent`");
    println!(
        "                                     --q8: 8-bit weights, about a quarter of the size"
    );
    println!(
        "                                     [--ner [--label-names labels.json]]: save a token-classification"
    );
    println!(
        "                                     checkpoint (classifier head, BIO labels from config id2label or"
    );
    println!(
        "                                     the JSON array) as an entity model for `ner-bert`"
    );
    println!(
        "                                     [--seg]: save a directory from bench/joint/export_seg.py"
    );
    println!("                                     (encoder + seg_head.safetensors) as a model for `seg-bert`");
    println!("  bert-tokenize <model> < lines      Token ids of each line");
    println!("  bert-hidden <model> <text>         Tokens and first hidden dimensions (JSON, for checking)");
    println!(
        "  sent-train-bert <base.model> <docs.tsv> <out.model> [--partial paras.tsv] [--epochs 2]"
    );
    println!(
        "                [--lr 5e-5] [--head-lr 1e-3] [--batch 16] [--threshold 0] [--window 0]"
    );
    println!("                [--checkpoint ckpt.model [--checkpoint-every 50]]  (resumes when it exists)");
    println!(
        "                                     Fine-tune a transformer for sentence segmentation"
    );
    println!("  romanize <text | ->                Romanize (RTGS) word by word; --raw: no segmentation,\n                                     --lexicon f.tsv (or THAI_NLP_ROMAN_LEXICON): exceptions");
    println!("  ner <text | ->                     Named entities (needs THAI_NLP_NER_MODEL)");
    println!("  ner-bert [--model m]... [--json] <text | - | --file f>");
    println!("                                     Transformer entities with character offsets (bert-import --ner");
    println!("                                     models, several are averaged; one text per line for - / --file)");
    println!("  seg-bert [--model m]... [--convention short] [--threshold 0.5] [--json] <text | - | --file f>");
    println!("                                     Transformer word segmentation (bert-import --seg models, several");
    println!("                                     are averaged; one text per line for - / --file; words joined by |)");
    println!("  ner-train <train.tsv> <out.model> [epochs] [log2 buckets, 18] [--clusters c.tsv]  Train NER on token<TAB>BIO tag");
    println!("  ner-eval <model> <test.tsv>        Entity-level precision / recall / F1");
    println!("  seg-train <train.conllu> <out.model> [epochs] [log2 buckets, 20]  Train the learned segmenter;");
    println!("                                     name=a.conllu,name2=b.conllu trains one style per corpus");
    println!();
    println!("OPTIONS (for tokenize, sent, dialect):");
    println!("  --json                             Output machine-readable JSON (ideal for jq / pipelines)");
    println!("  --file <path>                      Read input text from a UTF-8 file");
    println!("  --dict <path>                      Load custom dictionary file (1 word per line, tokenize)");
    println!(
        "  --dialect                          Include Isan/Northern/Southern words in tokenizer"
    );
    println!("  -V, --version                      Print version");
    println!("  -h, --help                         Print this help message");
    println!();
    println!("ENVIRONMENT:");
    println!("  THAI_NLP_POS_MODEL=<file>          Trained POS model for `tokenize`");
    println!("  THAI_NLP_NER_MODEL=<file>          NER model (ner-train) for `ner`");
    println!(
        "  THAI_NLP_NER_BERT_MODEL=<file>[:<file>...]  Transformer NER model(s) for `ner-bert`"
    );
    println!(
        "  THAI_NLP_SEG_BERT_MODEL=<file>[:<file>...]  Transformer word segmenter(s) for `seg-bert`"
    );
    println!("  THAI_NLP_SEG_MODEL=<file>          Learned segmenter (seg-train) for `tokenize` and `segment`");
    println!("  THAI_NLP_SEG_STYLE=<name>          Style of a multi-style segmenter (default: its first)");
    println!("  THAI_NLP_SENT_MODEL=<file>         Learned sentence model (sent-train, sent-train-nn) for `sent`");
    println!("  THAI_NLP_SENT_THRESHOLD=<t>        Override the model's threshold (log-odds)");
    println!("  THAI_NLP_SENT_WINDOW=<n>           Override the neural model's suppression window");
    println!("                                     (a transformer sentence model ends sentences only at word");
    println!("                                     ends when THAI_NLP_SEG_BERT_MODEL is set too)");
}

/// Escapes a string into a valid JSON string literal without external crates.
fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_str_array(items: &[&str]) -> String {
    let mut out = String::from("[");
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&json_str(item));
    }
    out.push(']');
    out
}

struct CmdOptions {
    json: bool,
    with_dialect: bool,
    dict_path: Option<String>,
    file_path: Option<String>,
    /// `sent`: every input line is a document of its own
    lines: bool,
    text_parts: Vec<String>,
}

fn parse_options(args: &[String]) -> CmdOptions {
    let mut opts = CmdOptions {
        json: false,
        with_dialect: false,
        dict_path: None,
        file_path: None,
        lines: false,
        text_parts: Vec::new(),
    };

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => opts.json = true,
            "--dialect" => opts.with_dialect = true,
            "--lines" => opts.lines = true,
            "--dict" => {
                if let Some(p) = args.get(i + 1) {
                    opts.dict_path = Some(p.clone());
                    i += 1;
                }
            }
            "--file" => {
                if let Some(p) = args.get(i + 1) {
                    opts.file_path = Some(p.clone());
                    i += 1;
                }
            }
            "--raw" => {}
            "--lexicon" => i += 1,
            other => opts.text_parts.push(other.to_owned()),
        }
        i += 1;
    }
    opts
}

fn resolve_input(opts: &CmdOptions) -> Result<String, String> {
    if let Some(path) = &opts.file_path {
        return fs::read_to_string(path)
            .map(|s| s.trim().to_owned())
            .map_err(|e| format!("failed to read file '{path}': {e}"));
    }

    let joined = opts.text_parts.join(" ");
    if joined.trim() == "-" {
        let mut buf = String::new();
        io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| format!("failed to read stdin: {e}"))?;
        Ok(buf.trim().to_owned())
    } else {
        Ok(joined)
    }
}

fn cmd_tokenize(opts: &CmdOptions) {
    let text = match resolve_input(opts) {
        Ok(t) if !t.is_empty() => t,
        Ok(_) => {
            print_usage();
            return;
        }
        Err(e) => {
            eprintln!("error: {e}");
            process::exit(1);
        }
    };

    let tokenizer = if let Some(dict_path) = &opts.dict_path {
        match Trie::from_file(dict_path) {
            Ok(dict) => Tokenizer::with_dict(dict),
            Err(e) => {
                eprintln!("error: failed to load dictionary '{dict_path}': {e}");
                process::exit(1);
            }
        }
    } else if opts.with_dialect {
        Tokenizer::with_dialects(&Dialect::ALL)
    } else {
        Tokenizer::new()
    };

    let stopwords = Stopwords::default_thai();
    let tagger = match env::var_os("THAI_NLP_POS_MODEL") {
        Some(path) => match PosTagger::load_from_file(&path) {
            Ok(t) => t,
            Err(e) => {
                eprintln!(
                    "error: cannot load POS model {}: {e}",
                    path.to_string_lossy()
                );
                std::process::exit(3);
            }
        },
        None => PosTagger::default_thai(),
    };

    let norm = normalize(&text);
    let segmenter = load_segmenter(None);
    let tokens = match &segmenter {
        Some(seg) => seg.segment_normalized(norm.as_ref(), false),
        None => tokenizer.tokenize_normalized(norm.as_ref(), false),
    };
    let content_tokens = stopwords.filter(tokens.iter().copied());
    let tags = tagger.tag(&tokens);

    if opts.json {
        let pos_items: Vec<String> = tokens
            .iter()
            .zip(tags.iter())
            .map(|(w, t)| format!("[{},{}]", json_str(w), json_str(t.as_str())))
            .collect();
        println!(
            "{{\"normalized\":{},\"tokens\":{},\"keywords\":{},\"pos\":[{}]}}",
            json_str(norm.as_ref()),
            json_str_array(&tokens),
            json_str_array(&content_tokens),
            pos_items.join(",")
        );
    } else {
        println!("Normalized : {norm}");
        println!("Tokens     : {}", tokens.join(" | "));
        println!("No-Stopword: {}", content_tokens.join(" | "));
        let tagged: Vec<String> = tokens
            .iter()
            .zip(tags.iter())
            .map(|(w, t)| format!("{w}/{t}"))
            .collect();
        println!("POS Tags   : {}", tagged.join(" "));
    }
}

/// The sentence splitter `sent` uses: the model in `THAI_NLP_SENT_MODEL`
/// (a transformer one ends sentences only at word ends when
/// `THAI_NLP_SEG_BERT_MODEL` is set too), else the rule-based one.
enum Splitter {
    Bert(SentenceBert, Option<SegEnsemble>),
    Net(SentenceNet),
    Linear(SentenceSegmenter),
    Rules,
}

impl Splitter {
    fn from_env() -> Self {
        let threshold = env::var("THAI_NLP_SENT_THRESHOLD")
            .ok()
            .and_then(|t| t.parse().ok());
        let window = env::var("THAI_NLP_SENT_WINDOW")
            .ok()
            .and_then(|w| w.parse().ok());
        let Some(path) = env::var_os("THAI_NLP_SENT_MODEL") else {
            return Self::Rules;
        };
        let bytes = fs::read(&path).unwrap_or_else(|e| {
            eprintln!(
                "error: cannot read sentence model {}: {e}",
                path.to_string_lossy()
            );
            process::exit(3);
        });
        let fail = |e: thai_nlp_core::Error| -> ! {
            eprintln!("error: bad sentence model {}: {e}", path.to_string_lossy());
            process::exit(3);
        };
        if SentenceBert::is_model(&bytes) {
            let mut m = SentenceBert::from_bytes(&bytes).unwrap_or_else(|e| fail(e));
            if let Some(t) = threshold {
                m.set_threshold(t);
            }
            if let Some(w) = window {
                m.set_window(w);
            }
            Self::Bert(m, seg_ensemble_from_env())
        } else if SentenceNet::is_model(&bytes) {
            let mut m = SentenceNet::from_bytes(&bytes).unwrap_or_else(|e| fail(e));
            if let Some(t) = threshold {
                m.set_threshold(t);
            }
            if let Some(w) = window {
                m.set_window(w);
            }
            Self::Net(m)
        } else {
            let mut m = SentenceSegmenter::from_bytes(&bytes).unwrap_or_else(|e| fail(e));
            if let Some(t) = threshold {
                m.set_threshold(t);
            }
            Self::Linear(m)
        }
    }

    fn split(&self, text: &str) -> Vec<String> {
        let own = |v: Vec<&str>| v.into_iter().map(str::to_owned).collect();
        match self {
            Self::Bert(m, None) => own(m.split(text)),
            Self::Bert(m, Some(seg)) => {
                // word spans are in characters; the splitter wants byte offsets
                let bytes: Vec<usize> = text
                    .char_indices()
                    .map(|(b, _)| b)
                    .chain(std::iter::once(text.len()))
                    .collect();
                let short = thai_nlp_core::seg_bert::parse_convention("short")
                    .unwrap_or([1.0, 0.0, 0.0, 0.0]);
                let ends: Vec<usize> = seg
                    .segment(text, &short, 0.5)
                    .into_iter()
                    .filter_map(|(_, e)| bytes.get(e).copied())
                    .collect();
                own(m.split_at_words(text, &ends))
            }
            Self::Net(m) => own(m.split(text)),
            Self::Linear(m) => own(m.split(text)),
            Self::Rules => own(sent_tokenize(text)),
        }
    }
}

/// The transformer word segmenter(s) in `THAI_NLP_SEG_BERT_MODEL`, if set.
fn seg_ensemble_from_env() -> Option<SegEnsemble> {
    let paths: Vec<std::path::PathBuf> = env::split_paths(&env::var_os("THAI_NLP_SEG_BERT_MODEL")?)
        .filter(|p| !p.as_os_str().is_empty())
        .collect();
    if paths.is_empty() {
        return None;
    }
    let models = paths
        .iter()
        .map(|p| {
            let bytes = fs::read(p).unwrap_or_else(|e| {
                eprintln!("error: cannot read {}: {e}", p.display());
                process::exit(3);
            });
            SegBert::from_bytes(&bytes).unwrap_or_else(|e| {
                eprintln!("error: bad model {}: {e}", p.display());
                process::exit(3);
            })
        })
        .collect();
    Some(SegEnsemble::new(models).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        process::exit(3);
    }))
}

fn cmd_sent(opts: &CmdOptions) {
    let text = match resolve_input(opts) {
        Ok(t) if !t.is_empty() => t,
        Ok(_) => {
            print_usage();
            return;
        }
        Err(e) => {
            eprintln!("error: {e}");
            process::exit(1);
        }
    };
    let splitter = Splitter::from_env();
    if opts.lines {
        // one document per line, one result line each
        for line in text.lines() {
            let sentences = splitter.split(line);
            if opts.json {
                println!(
                    "{{\"sentences\":{}}}",
                    json_str_array(&sentences.iter().map(String::as_str).collect::<Vec<_>>())
                );
            } else {
                println!("{}", sentences.join("\t"));
            }
        }
        return;
    }
    let sentences = splitter.split(&text);
    if opts.json {
        println!(
            "{{\"sentences\":{}}}",
            json_str_array(&sentences.iter().map(String::as_str).collect::<Vec<_>>())
        );
    } else {
        for (i, s) in sentences.iter().enumerate() {
            println!("[{}] {s}", i + 1);
        }
    }
}

fn dialect_code(d: DetectedDialect) -> &'static str {
    match d {
        DetectedDialect::Central => "central",
        DetectedDialect::Isan => "isan",
        DetectedDialect::Northern => "northern",
        DetectedDialect::Southern => "southern",
    }
}

fn cmd_dialect(opts: &CmdOptions) {
    let text = match resolve_input(opts) {
        Ok(t) if !t.is_empty() => t,
        Ok(_) => {
            print_usage();
            return;
        }
        Err(e) => {
            eprintln!("error: {e}");
            process::exit(1);
        }
    };

    let analyzer = DialectAnalyzer::new();
    let (report, central) = analyzer.to_central_auto(&text);
    let tokens = analyzer.tokenizer().tokenize(&text, false);
    let token_refs: Vec<&str> = tokens.iter().map(String::as_str).collect();

    if opts.json {
        println!(
            "{{\"detected\":{},\"detected_th\":{},\"scores\":{{\"isan\":{},\"northern\":{},\"southern\":{}}},\"tokens\":{},\"central\":{}}}",
            json_str(dialect_code(report.detected)),
            json_str(report.detected.thai_name()),
            report.scores.isan,
            report.scores.northern,
            report.scores.southern,
            json_str_array(&token_refs),
            json_str(&central),
        );
    } else {
        println!(
            "Detected : {} (Isan={}, Northern={}, Southern={})",
            report.detected, report.scores.isan, report.scores.northern, report.scores.southern
        );
        println!("Tokens   : {}", tokens.join(" | "));
        let markers: Vec<String> = report
            .matched_markers
            .iter()
            .map(|(w, d)| format!("{w}({})", d.thai_name()))
            .collect();
        println!(
            "Markers  : {}",
            if markers.is_empty() {
                String::from("-")
            } else {
                markers.join(", ")
            }
        );
        println!("Central  : {central}");
    }
}

fn cmd_eval() {
    let tokenizer = Tokenizer::new();
    let gold_set: Vec<(&str, Vec<&str>)> = vec![
        ("ฉันกินข้าวที่บ้าน", vec!["ฉัน", "กิน", "ข้าว", "ที่บ้าน"]),
        (
            "เราพัฒนาระบบภาษาไทยด้วยRust",
            vec!["เรา", "พัฒนา", "ระบบ", "ภาษาไทย", "ด้วย", "Rust"],
        ),
        (
            "วันนี้วันหยุดอากาศดีมากครับ",
            vec!["วันนี้", "วันหยุด", "อากาศ", "ดี", "มาก", "ครับ"],
        ),
        (
            "การเดินทางในกรุงเทพมหานครสะดวกแล้ว",
            vec!["การเดินทาง", "ใน", "กรุงเทพมหานคร", "สะดวก", "แล้ว"],
        ),
        (
            "วิศวกรออกแบบโครงสร้างข้อมูลเพื่อความเร็ว",
            vec!["วิศวกร", "ออกแบบ", "โครงสร้าง", "ข้อมูล", "เพื่อ", "ความเร็ว"],
        ),
        (
            "ดูที่ https://rust-lang.org ราคา 1,250.50 บาท 🚀",
            vec![
                "ดู",
                "ที่",
                "https://rust-lang.org",
                "ราคา",
                "1,250.50",
                "บาท",
                "🚀",
            ],
        ),
        (
            "เเม่น้ำ\u{200B}ก\u{0E4D}\u{0E48}\u{0E32}สวยมาก",
            vec!["แม่น้ำ", "ก่ำ", "สวย", "มาก"],
        ),
    ];

    let predicted_storage: Vec<Vec<String>> = gold_set
        .iter()
        .map(|(text, _)| tokenizer.tokenize(text, false))
        .collect();

    let pred_refs: Vec<Vec<&str>> = predicted_storage
        .iter()
        .map(|v| v.iter().map(String::as_str).collect())
        .collect();

    let pairs: Vec<(&[&str], &[&str])> = pred_refs
        .iter()
        .zip(gold_set.iter())
        .map(|(p, (_, g))| (p.as_slice(), g.as_slice()))
        .collect();

    let metrics = evaluate_corpus(&pairs);
    println!(
        "=== Word Segmentation Evaluation ({} sentences) ===",
        gold_set.len()
    );
    println!("{metrics}");
}

struct BenchStats {
    name: &'static str,
    iterations: usize,
    total_bytes: usize,
    total_secs: f64,
    avg_us: f64,
    p50_us: f64,
    p95_us: f64,
    p99_us: f64,
}

impl BenchStats {
    fn print(&self) {
        let mb_per_sec = if self.total_secs > 0.0 {
            (self.total_bytes as f64 / (1024.0 * 1024.0)) / self.total_secs
        } else {
            0.0
        };
        println!(
            "{:<18} | {:>7.2} MB/s | avg {:>7.2} µs | p50 {:>7.2} µs | p95 {:>7.2} µs | p99 {:>7.2} µs (n={})",
            self.name, mb_per_sec, self.avg_us, self.p50_us, self.p95_us, self.p99_us, self.iterations
        );
    }
}

fn run_bench<F>(name: &'static str, payload_bytes: usize, iterations: usize, mut f: F) -> BenchStats
where
    F: FnMut() -> usize,
{
    let mut sink = 0usize;
    for _ in 0..50 {
        sink = sink.wrapping_add(f());
    }

    let mut latencies_ns = Vec::with_capacity(iterations);
    let wall_start = Instant::now();
    for _ in 0..iterations {
        let t0 = Instant::now();
        sink = sink.wrapping_add(f());
        latencies_ns.push(t0.elapsed().as_nanos() as u64);
    }
    let total_secs = wall_start.elapsed().as_secs_f64();

    if sink == usize::MAX {
        println!("sink={sink}");
    }

    latencies_ns.sort_unstable();
    let sum_ns: u128 = latencies_ns.iter().map(|&x| x as u128).sum();
    let avg_us = (sum_ns as f64 / iterations.max(1) as f64) / 1_000.0;
    let pct = |p: f64| -> f64 {
        let idx = ((iterations as f64 * p) as usize).min(iterations.saturating_sub(1));
        latencies_ns.get(idx).copied().unwrap_or(0) as f64 / 1_000.0
    };

    BenchStats {
        name,
        iterations,
        total_bytes: payload_bytes * iterations,
        total_secs,
        avg_us,
        p50_us: pct(0.50),
        p95_us: pct(0.95),
        p99_us: pct(0.99),
    }
}

fn cmd_bench() {
    let tokenizer = Tokenizer::new();
    let stopwords = Stopwords::default_thai();
    let tagger = PosTagger::default_thai();
    let dialect = DialectAnalyzer::new();

    let base_paragraph = "เราพัฒนาระบบประมวลผลภาษาไทยแบบ Zero-Dependency ด้วยภาษา Rust ที่ทำงานเร็วและปลอดภัยต่อหน่วยความจำ \
        วันนี้วันหยุดอากาศดีมากครับ การเดินทางในกรุงเทพมหานครสะดวกแล้ว ดูข้อมูลเพิ่มเติมที่ https://rust-lang.org ราคา 1,250.50 บาท 🚀 ";
    let sample = base_paragraph.repeat(4);
    let dirty_sample = format!("เเม่น้ำ\u{200B}ก\u{0E4D}\u{0E48}\u{0E32} {sample}");
    let dialect_sample =
        "ข่อยบ่ฮู้ว่าเจ้าเฮ็ดหยัง แซ่บหลายเด้อ เปิ้นไปแอ่วกาด กิ๋นข้าวลำแต้ๆ โหม๋เราไปหลาด หรอยจังฮู้ ".repeat(6);
    let normalized_tokens = tokenizer.tokenize_normalized(&sample, false);

    let iters = 1_000;
    println!(
        "=== Custom Benchmark (std::time::Instant) | payload={} bytes ({} chars) ===",
        sample.len(),
        sample.chars().count()
    );
    println!(
        "Dictionary: {} words ({} Trie nodes) | Stopwords: {} | POS features: {}",
        tokenizer.dict().len(),
        tokenizer.dict().node_count(),
        stopwords.len(),
        tagger.feature_count()
    );
    println!();

    run_bench("normalize(clean)", sample.len(), iters, || {
        normalize(&sample).len()
    })
    .print();

    run_bench("normalize(dirty)", dirty_sample.len(), iters, || {
        normalize(&dirty_sample).len()
    })
    .print();

    run_bench("tcc_iter", sample.len(), iters, || {
        tcc_iter(&sample).count()
    })
    .print();

    run_bench("newmm(tokenize)", sample.len(), iters, || {
        tokenizer.tokenize_normalized(&sample, false).len()
    })
    .print();

    run_bench("dialect.detect", dialect_sample.len(), iters, || {
        dialect.detect(&dialect_sample).matched_markers.len()
    })
    .print();

    run_bench("stopwords.filter", sample.len(), iters, || {
        stopwords.filter(normalized_tokens.iter().copied()).len()
    })
    .print();

    run_bench("soundex(lk82)", sample.len(), iters, || {
        normalized_tokens.iter().map(|w| lk82(w).len()).sum()
    })
    .print();

    run_bench("pos_tagger.tag", sample.len(), iters, || {
        tagger.tag(&normalized_tokens).len()
    })
    .print();
}

fn cmd_bench_corpus(dict_path: &str, text_path: &str, iters: usize, dump_path: Option<&str>) {
    let t_load = Instant::now();
    let dict = match Trie::from_file(dict_path) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("Failed to load dictionary {dict_path}: {e}");
            process::exit(1);
        }
    };
    let load_ms = t_load.elapsed().as_secs_f64() * 1_000.0;

    let text = match fs::read_to_string(text_path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("Failed to read text {text_path}: {e}");
            process::exit(1);
        }
    };

    let tokenizer = Tokenizer::with_dict(dict);
    let stats = run_bench("thai-nlp-core", text.len(), iters, || {
        tokenizer.tokenize_normalized(&text, true).len()
    });

    if let Some(out_file) = dump_path {
        let tokens = tokenizer.tokenize_normalized(&text, true);
        let _ = fs::write(out_file, tokens.join("\n"));
    }

    let chars = text.chars().count();
    let chars_per_sec = if stats.total_secs > 0.0 {
        (chars * iters) as f64 / stats.total_secs
    } else {
        0.0
    };
    let mb_per_sec = if stats.total_secs > 0.0 {
        (stats.total_bytes as f64 / (1024.0 * 1024.0)) / stats.total_secs
    } else {
        0.0
    };

    println!(
        "RUST_RESULT|words={}|nodes={}|load_ms={:.2}|mb_s={:.2}|chars_s={:.0}|avg_us={:.2}|p50_us={:.2}|p95_us={:.2}|p99_us={:.2}",
        tokenizer.dict().len(),
        tokenizer.dict().node_count(),
        load_ms,
        mb_per_sec,
        chars_per_sec,
        stats.avg_us,
        stats.p50_us,
        stats.p95_us,
        stats.p99_us,
    );
}

fn cmd_spell(text: &str) {
    let tokenizer = Tokenizer::new();
    let checker = SpellChecker::new();
    let found = checker.check_text(&tokenizer, text, 5);
    if found.is_empty() {
        println!("No unknown words.");
        return;
    }
    for m in &found {
        let sugg = if m.suggestions.is_empty() {
            String::from("(no suggestion)")
        } else {
            m.suggestions.join(", ")
        };
        println!("{} @{} -> {sugg}", m.word, m.offset);
    }
    std::process::exit(1);
}

fn cmd_num(input: &str) {
    let ascii: String = thai_digits_to_arabic(input)
        .chars()
        .filter(|&c| c != ',')
        .collect();
    if let Ok(n) = ascii.trim().parse::<u64>() {
        println!("{}", num_to_thaiword(n));
    } else if let Some(n) = thaiword_to_num(input) {
        println!("{n}");
    } else {
        eprintln!("error: not a number or Thai number words: {input}");
        std::process::exit(3);
    }
}

fn read_file_or_exit(path: &str) -> String {
    fs::read_to_string(path).unwrap_or_else(|e| {
        eprintln!("error: cannot read {path}: {e}");
        std::process::exit(3);
    })
}

fn cmd_pos_train(train: &str, out: &str, epochs: usize) {
    let corpus = parse_conllu(&read_file_or_exit(train)).unwrap_or_else(|e| {
        eprintln!("error: {train}: {e}");
        std::process::exit(3);
    });
    let tokens: usize = corpus.iter().map(Vec::len).sum();
    let start = Instant::now();
    let mut tagger = PosTagger::new();
    tagger.train_owned(&corpus, epochs);
    let (ok, total) = tagger.accuracy(&corpus);
    if let Err(e) = tagger.save_to_file(out) {
        eprintln!("error: cannot write {out}: {e}");
        std::process::exit(3);
    }
    println!(
        "trained on {} sentences / {tokens} tokens, {epochs} epochs in {:.1}s; train accuracy {:.2}%; saved {out}",
        corpus.len(),
        start.elapsed().as_secs_f64(),
        pct(ok, total)
    );
}

fn pct(ok: usize, total: usize) -> f64 {
    if total == 0 {
        0.0
    } else {
        ok as f64 * 100.0 / total as f64
    }
}

fn cmd_seg_train(train: &str, out: &str, epochs: usize, buckets_log2: u32) {
    let read = |path: &str| {
        parse_conllu_words(&read_file_or_exit(path)).unwrap_or_else(|e| {
            eprintln!("error: {path}: {e}");
            std::process::exit(3);
        })
    };
    let start = Instant::now();
    let mut seg = Segmenter::with_tokenizer(Tokenizer::new(), 1usize << buckets_log2.clamp(10, 26));
    // `name=a.conllu,name2=b.conllu`: one style per corpus.
    let corpus: Vec<Vec<String>>;
    if train.contains('=') {
        let mut named: Vec<(String, Vec<Vec<String>>)> = Vec::new();
        for part in train.split(',') {
            let Some((name, path)) = part.split_once('=') else {
                eprintln!("error: expected name=file.conllu, got {part:?}");
                std::process::exit(2);
            };
            let words = read(path);
            if let Some((_, c)) = named.iter_mut().find(|(n, _)| n == name) {
                c.extend(words);
            } else {
                named.push((name.to_string(), words));
            }
        }
        let refs: Vec<(&str, &[Vec<String>])> = named
            .iter()
            .map(|(n, c)| (n.as_str(), c.as_slice()))
            .collect();
        if let Err(e) = seg.train_styles(&refs, epochs) {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
        corpus = named.into_iter().flat_map(|(_, c)| c).collect();
    } else {
        corpus = read(train);
        seg.train(&corpus, epochs);
    }
    if let Err(e) = seg.save_to_file(out) {
        eprintln!("error: cannot write {out}: {e}");
        std::process::exit(3);
    }
    println!(
        "trained on {} sentences, {epochs} epochs in {:.1}s; {} weights{}; saved {out}",
        corpus.len(),
        start.elapsed().as_secs_f64(),
        seg.feature_count(),
        if seg.styles().is_empty() {
            String::new()
        } else {
            format!("; styles {}", seg.styles().join(", "))
        }
    );
}

fn cmd_sent_train(
    train: &str,
    out: &str,
    epochs: usize,
    buckets_log2: u32,
    clusters: Option<&str>,
    threshold: f32,
) {
    let docs = parse_sentence_docs(&read_file_or_exit(train));
    let start = Instant::now();
    let mut model =
        SentenceSegmenter::with_tokenizer(Tokenizer::new(), 1usize << buckets_log2.clamp(10, 26));
    if let Some(path) = clusters {
        let table = ClusterTable::parse(&read_file_or_exit(path)).unwrap_or_else(|e| {
            eprintln!("error: {path}: {e}");
            std::process::exit(3);
        });
        model = model.with_clusters(table);
    }
    model.train(&docs, epochs);
    model.set_threshold(threshold);
    if let Err(e) = model.save_to_file(out) {
        eprintln!("error: cannot write {out}: {e}");
        std::process::exit(3);
    }
    println!(
        "trained on {} documents, {epochs} epochs in {:.1}s; {} weights; saved {out}",
        docs.len(),
        start.elapsed().as_secs_f64(),
        model.feature_count()
    );
}

/// Piece ids a corpus uses under the full vocabulary, plus every
/// single-character piece (with and without the word marker).
fn bert_keep_ids(dir: &str, corpus: &str) -> Vec<u32> {
    let tj = read_file_or_exit(&format!("{dir}/tokenizer.json"));
    let full = Unigram::from_tokenizer_json(&tj).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        process::exit(3);
    });
    let mut keep = vec![false; full.len()];
    for i in 0..full.len() as u32 {
        if let Some(p) = full.piece(i) {
            let n = p.trim_start_matches('\u{2581}').chars().count();
            if n <= 1 {
                keep[i as usize] = true;
            }
        }
    }
    let text = read_file_or_exit(corpus);
    for line in text.lines() {
        for t in full.encode(line) {
            keep[t.id as usize] = true;
        }
    }
    (0..full.len() as u32)
        .filter(|&i| keep[i as usize])
        .collect()
}

fn cmd_bert_import(
    dir: &str,
    out: &str,
    labels: usize,
    keep_corpus: Option<&str>,
    sentence: Option<(f32, u32)>,
    q8: bool,
    ner: Option<Option<&str>>,
) {
    if let Some(names) = ner {
        cmd_ner_import(dir, out, names, q8);
        return;
    }
    let keep = keep_corpus.map(|c| bert_keep_ids(dir, c));
    let model = Bert::from_hf_dir(dir, labels, keep.as_deref(), 1).unwrap_or_else(|e| {
        eprintln!("error: cannot import {dir}: {e}");
        process::exit(3);
    });
    let c = model.config();
    let params = model.param_count();
    let bytes = match sentence {
        // a checkpoint already fine-tuned for sentence ends
        Some((threshold, window)) => {
            let m = SentenceBert::from_bert(model, threshold, window).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                process::exit(3);
            });
            if q8 {
                m.to_bytes_q8()
            } else {
                m.to_bytes()
            }
        }
        None if q8 => model.to_bytes_q8(),
        None => model.to_bytes(),
    };
    fs::write(out, bytes).unwrap_or_else(|e| {
        eprintln!("error: cannot write {out}: {e}");
        process::exit(3);
    });
    eprintln!(
        "imported {dir}: {} layers, hidden {}, vocabulary {}, {params} parameters; saved {out}",
        c.layers, c.hidden, c.vocab
    );
}

/// `bert-import --seg`: an exported joint checkpoint as a [`SegBert`] model.
fn cmd_seg_import(dir: &str, out: &str, q8: bool) {
    let fail = |m: String| -> ! {
        eprintln!("error: {m}");
        process::exit(3);
    };
    let model =
        SegBert::from_dir(dir).unwrap_or_else(|e| fail(format!("cannot import {dir}: {e}")));
    let bytes = if q8 {
        model.to_bytes_q8()
    } else {
        model.to_bytes()
    };
    fs::write(out, bytes).unwrap_or_else(|e| fail(format!("cannot write {out}: {e}")));
    let c = model.bert().config();
    eprintln!(
        "imported {dir}: {} layers, hidden {}, {} parameters; saved {out}",
        c.layers,
        c.hidden,
        model.bert().param_count()
    );
}

/// `seg-bert`: words of each input line (`--json`: words with character offsets).
fn cmd_seg_bert(args: &[String]) {
    let mut models: Vec<std::path::PathBuf> = Vec::new();
    let (mut json, mut file, mut parts) = (false, None, Vec::new());
    let (mut conv, mut threshold) = ("short".to_owned(), 0.5f32);
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => json = true,
            "--model" | "--file" | "--convention" | "--threshold" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("error: {} needs a value", args[i]);
                    process::exit(1);
                };
                match args[i].as_str() {
                    "--model" => models.extend(env::split_paths(v)),
                    "--file" => file = Some(v.clone()),
                    "--convention" => conv.clone_from(v),
                    _ => {
                        threshold = v.parse().unwrap_or_else(|_| {
                            eprintln!("error: bad --threshold {v}");
                            process::exit(1);
                        });
                    }
                }
                i += 1;
            }
            other => parts.push(other.to_owned()),
        }
        i += 1;
    }
    let weights = thai_nlp_core::seg_bert::parse_convention(&conv).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        process::exit(1);
    });
    if models.is_empty() {
        if let Some(v) = env::var_os("THAI_NLP_SEG_BERT_MODEL") {
            models.extend(env::split_paths(&v));
        }
    }
    if models.is_empty() {
        eprintln!("error: set THAI_NLP_SEG_BERT_MODEL or pass --model (see bert-import --seg)");
        process::exit(3);
    }
    let texts: Vec<String> = if let Some(f) = &file {
        let t = fs::read_to_string(f).unwrap_or_else(|e| {
            eprintln!("error: failed to read file '{f}': {e}");
            process::exit(1);
        });
        t.lines().map(str::to_owned).collect()
    } else if parts.join(" ").trim() == "-" {
        let mut buf = String::new();
        if let Err(e) = io::stdin().read_to_string(&mut buf) {
            eprintln!("error: failed to read stdin: {e}");
            process::exit(1);
        }
        buf.lines().map(str::to_owned).collect()
    } else if parts.is_empty() {
        print_usage();
        return;
    } else {
        vec![parts.join(" ")]
    };
    let loaded: Vec<SegBert> = models
        .iter()
        .map(|p| {
            let bytes = fs::read(p).unwrap_or_else(|e| {
                eprintln!("error: cannot read {}: {e}", p.display());
                process::exit(3);
            });
            SegBert::from_bytes(&bytes).unwrap_or_else(|e| {
                eprintln!("error: bad model {}: {e}", p.display());
                process::exit(3);
            })
        })
        .collect();
    let ens = SegEnsemble::new(loaded).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        process::exit(3);
    });
    for (text, spans) in texts
        .iter()
        .zip(ens.segment_batch(&texts, &weights, threshold))
    {
        let chars: Vec<char> = text.chars().collect();
        let word = |a: usize, b: usize| chars[a..b].iter().collect::<String>();
        if json {
            let items: Vec<String> = spans
                .iter()
                .map(|&(a, b)| {
                    format!(
                        "{{\"text\":{},\"start\":{a},\"end\":{b}}}",
                        json_str(&word(a, b))
                    )
                })
                .collect();
            println!("[{}]", items.join(","));
        } else {
            let words: Vec<String> = spans.iter().map(|&(a, b)| word(a, b)).collect();
            println!("{}", words.join("|"));
        }
    }
}

/// `bert-import --ner`: a token-classification checkpoint as a [`NerBert`] model.
fn cmd_ner_import(dir: &str, out: &str, label_file: Option<&str>, q8: bool) {
    let fail = |m: String| -> ! {
        eprintln!("error: {m}");
        process::exit(3);
    };
    let labels = label_file.map(|f| {
        let text = fs::read_to_string(f).unwrap_or_else(|e| fail(format!("cannot read {f}: {e}")));
        thai_nlp_core::ner_bert::parse_labels(&text).unwrap_or_else(|e| fail(format!("{f}: {e}")))
    });
    let model = NerBert::from_hf_dir(dir, labels)
        .unwrap_or_else(|e| fail(format!("cannot import {dir}: {e}")));
    let bytes = if q8 {
        model.to_bytes_q8()
    } else {
        model.to_bytes()
    };
    fs::write(out, bytes).unwrap_or_else(|e| fail(format!("cannot write {out}: {e}")));
    let c = model.bert().config();
    eprintln!(
        "imported {dir}: {} layers, hidden {}, {} labels, {} parameters; saved {out}",
        c.layers,
        c.hidden,
        model.labels().len(),
        model.bert().param_count()
    );
}

/// `ner-bert`: entities of each input line with character offsets.
fn cmd_ner_bert(args: &[String]) {
    let mut models: Vec<std::path::PathBuf> = Vec::new();
    let (mut json, mut file, mut parts) = (false, None, Vec::new());
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => json = true,
            "--model" | "--file" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("error: {} needs a value", args[i]);
                    process::exit(1);
                };
                if args[i] == "--model" {
                    models.extend(env::split_paths(v));
                } else {
                    file = Some(v.clone());
                }
                i += 1;
            }
            other => parts.push(other.to_owned()),
        }
        i += 1;
    }
    if models.is_empty() {
        if let Some(v) = env::var_os("THAI_NLP_NER_BERT_MODEL") {
            models.extend(env::split_paths(&v));
        }
    }
    if models.is_empty() {
        eprintln!("error: set THAI_NLP_NER_BERT_MODEL or pass --model (see bert-import --ner)");
        process::exit(3);
    }
    let texts: Vec<String> = if let Some(f) = &file {
        let t = fs::read_to_string(f).unwrap_or_else(|e| {
            eprintln!("error: failed to read file '{f}': {e}");
            process::exit(1);
        });
        t.lines().map(str::to_owned).collect()
    } else if parts.join(" ").trim() == "-" {
        let mut buf = String::new();
        if let Err(e) = io::stdin().read_to_string(&mut buf) {
            eprintln!("error: failed to read stdin: {e}");
            process::exit(1);
        }
        buf.lines().map(str::to_owned).collect()
    } else if parts.is_empty() {
        print_usage();
        return;
    } else {
        vec![parts.join(" ")]
    };
    let loaded: Vec<NerBert> = models
        .iter()
        .map(|p| {
            let bytes = fs::read(p).unwrap_or_else(|e| {
                eprintln!("error: cannot read {}: {e}", p.display());
                process::exit(3);
            });
            NerBert::from_bytes(&bytes).unwrap_or_else(|e| {
                eprintln!("error: bad model {}: {e}", p.display());
                process::exit(3);
            })
        })
        .collect();
    let ens = NerEnsemble::new(loaded).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        process::exit(3);
    });
    for (text, ents) in texts.iter().zip(ens.entities_batch(&texts)) {
        let chars: Vec<char> = text.chars().collect();
        let surface = |a: usize, b: usize| {
            chars[a.min(chars.len())..b.min(chars.len())]
                .iter()
                .collect::<String>()
        };
        if json {
            let items: Vec<String> = ents
                .iter()
                .map(|(a, b, t)| {
                    format!(
                        "{{\"label\":{},\"text\":{},\"start\":{a},\"end\":{b}}}",
                        json_str(t),
                        json_str(&surface(*a, *b))
                    )
                })
                .collect();
            println!("[{}]", items.join(","));
        } else {
            for (a, b, t) in &ents {
                println!("{t}\t{}\t{a}\t{b}", surface(*a, *b));
            }
        }
    }
}

fn load_bert(path: &str) -> Bert {
    let bytes = fs::read(path).unwrap_or_else(|e| {
        eprintln!("error: cannot read {path}: {e}");
        process::exit(3);
    });
    if SentenceBert::is_model(&bytes) {
        return SentenceBert::from_bytes(&bytes)
            .map(SentenceBert::into_bert)
            .unwrap_or_else(|e| {
                eprintln!("error: bad model {path}: {e}");
                process::exit(3);
            });
    }
    if SegBert::is_model(&bytes) {
        return SegBert::from_bytes(&bytes)
            .map(|m| m.bert().clone())
            .unwrap_or_else(|e| {
                eprintln!("error: bad model {path}: {e}");
                process::exit(3);
            });
    }
    if NerBert::is_model(&bytes) {
        return NerBert::from_bytes(&bytes)
            .map(NerBert::into_bert)
            .unwrap_or_else(|e| {
                eprintln!("error: bad model {path}: {e}");
                process::exit(3);
            });
    }
    Bert::from_bytes(&bytes).map(|m| m.0).unwrap_or_else(|e| {
        eprintln!("error: bad model {path}: {e}");
        process::exit(3);
    })
}

/// Token ids of each stdin line, space separated.
fn cmd_bert_tokenize(path: &str) {
    let m = load_bert(path);
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin()
        .lock()
        .lines()
        .map_while(std::result::Result::ok)
    {
        let ids: Vec<String> = m.tokenize(&line).iter().map(|t| t.id.to_string()).collect();
        let _ = writeln!(out, "{}", ids.join(" "));
    }
}

/// Tokens, ids and the first hidden dimensions of `text`, as JSON (for checking an import).
fn cmd_bert_hidden(path: &str, text: &str) {
    let m = load_bert(path);
    let toks = m.tokenize(text);
    let ids: Vec<u32> = toks.iter().map(|t| t.id).collect();
    let input = m.wrap(&ids);
    let hid = m.hidden_states(&input);
    let h = m.config().hidden;
    let pieces: Vec<&str> = input
        .iter()
        .map(|&i| m.vocab().piece(i).unwrap_or("?"))
        .collect();
    let rows: Vec<String> = hid
        .chunks(h)
        .map(|r| {
            format!(
                "[{}]",
                r.iter()
                    .take(8)
                    .map(|v| format!("{v:.6}"))
                    .collect::<Vec<_>>()
                    .join(",")
            )
        })
        .collect();
    let mean_abs = hid.iter().map(|v| v.abs()).sum::<f32>() / hid.len().max(1) as f32;
    println!(
        "{{\"tokens\":{},\"hidden_first8\":[{}],\"mean_abs\":{mean_abs}}}",
        json_str_array(&pieces),
        rows.join(",")
    );
}

fn cmd_sent_train_bert(
    base: &str,
    train: &str,
    out: &str,
    partial: Option<&str>,
    mut tc: BertTrainConfig,
    (threshold, window): (f32, u32),
    ckpt: Option<&str>,
) {
    // resume from the checkpoint when it exists
    let resume = ckpt.and_then(|c| {
        let bytes = fs::read(c).ok()?;
        let step: usize = fs::read_to_string(format!("{c}.step"))
            .ok()?
            .trim()
            .parse()
            .ok()?;
        let m = SentenceBert::from_bytes(&bytes).ok()?;
        Some((m.into_bert(), step))
    });
    let bert = match resume {
        Some((b, step)) => {
            eprintln!("resuming from {} at step {step}", ckpt.unwrap_or_default());
            tc.start_step = step;
            b
        }
        None => load_bert(base),
    };
    if bert.config().labels != 1 {
        eprintln!(
            "error: {base} has {} head logits; import it with --labels 1",
            bert.config().labels
        );
        process::exit(3);
    }
    let docs = parse_sentence_docs(&read_file_or_exit(train));
    let partial = partial
        .map(|p| parse_sentence_docs(&read_file_or_exit(p)))
        .unwrap_or_default();
    let start = Instant::now();
    let mut model = SentenceBert::train(
        bert,
        &docs,
        &partial,
        tc,
        |line| eprintln!("{line} ({:.0}s)", start.elapsed().as_secs_f64()),
        |step, bytes| {
            if let Some(c) = ckpt {
                // write, then rename, so a crash never leaves a torn checkpoint
                let tmp = format!("{c}.tmp");
                if fs::write(&tmp, bytes).is_ok() && fs::rename(&tmp, c).is_ok() {
                    let _ = fs::write(format!("{c}.step"), step.to_string());
                }
            }
        },
    );
    model.set_threshold(threshold);
    model.set_window(window);
    model.save_to_file(out).unwrap_or_else(|e| {
        eprintln!("error: cannot write {out}: {e}");
        process::exit(3);
    });
    eprintln!(
        "trained on {} + {} documents in {:.0}s; saved {out}",
        docs.len(),
        partial.len(),
        start.elapsed().as_secs_f64()
    );
}

fn cmd_sent_train_nn(
    train: &str,
    out: &str,
    shape: CnnConfig,
    partial: Option<&str>,
    dict_features: bool,
    tc: TrainConfig,
    (threshold, window): (f32, u32),
) {
    let docs = parse_sentence_docs(&read_file_or_exit(train));
    let partial = partial
        .map(|p| parse_sentence_docs(&read_file_or_exit(p)))
        .unwrap_or_default();
    let start = Instant::now();
    let mut model = SentenceNet::train(&docs, &partial, shape, dict_features, tc, |line| {
        eprintln!("{line} ({:.0}s)", start.elapsed().as_secs_f64());
    });
    model.set_threshold(threshold);
    model.set_window(window);
    if let Err(e) = model.save_to_file(out) {
        eprintln!("error: cannot write {out}: {e}");
        std::process::exit(3);
    }
    println!(
        "trained on {} documents in {:.1}s; {} parameters; saved {out}",
        docs.len(),
        start.elapsed().as_secs_f64(),
        model.network().param_count()
    );
}

fn cmd_pos_eval(model: &str, test: &str) {
    let tagger = PosTagger::load_from_file(model).unwrap_or_else(|e| {
        eprintln!("error: cannot load {model}: {e}");
        std::process::exit(3);
    });
    let corpus = parse_conllu(&read_file_or_exit(test)).unwrap_or_else(|e| {
        eprintln!("error: {test}: {e}");
        std::process::exit(3);
    });
    let (ok, total) = tagger.accuracy(&corpus);
    println!("accuracy {:.2}% ({ok}/{total} tokens)", pct(ok, total));
}

/// The learned segmenter in `THAI_NLP_SEG_MODEL`, if set, following `style`
/// (else `THAI_NLP_SEG_STYLE`, else the model's first style).
fn load_segmenter(style: Option<&str>) -> Option<Segmenter> {
    let path = env::var_os("THAI_NLP_SEG_MODEL")?;
    let mut seg = Segmenter::load_from_file(&path).unwrap_or_else(|e| {
        eprintln!(
            "error: cannot load segmenter model {}: {e}",
            path.to_string_lossy()
        );
        std::process::exit(3);
    });
    let style = style.map(str::to_owned).or_else(|| {
        env::var("THAI_NLP_SEG_STYLE")
            .ok()
            .filter(|s| !s.is_empty())
    });
    if let Some(style) = style {
        if let Err(e) = seg.set_style(&style) {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    }
    Some(seg)
}

/// Segments stdin line by line (dictionary `newmm`, or the learned model in
/// `THAI_NLP_SEG_MODEL`) and writes the words joined by `sep`.
fn cmd_segment(sep: &str, style: Option<&str>) {
    use std::io::{BufRead, Write};
    let tokenizer = Tokenizer::new();
    let segmenter = load_segmenter(style);
    let stdin = io::stdin();
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in stdin.lock().lines() {
        let line = line.unwrap_or_else(|e| {
            eprintln!("error: reading stdin: {e}");
            std::process::exit(3);
        });
        let norm = normalize(&line);
        let words = match &segmenter {
            Some(seg) => seg.segment_normalized(&norm, false),
            None => tokenizer.tokenize_normalized(&norm, false),
        };
        if writeln!(out, "{}", words.join(sep)).is_err() {
            std::process::exit(3);
        }
    }
}

/// Splits a dictionary compound into two dictionary words of at least two
/// characters each (`ไปเที่ยว` -> `ไป`, `เที่ยว`), so each is romanized as a
/// word, when the split does not change the reading; otherwise returns the
/// word whole.
fn split_compound<'a>(word: &'a str, dict: &mut Trie) -> Vec<&'a str> {
    let starts_syllable =
        |c: char| ('\u{0E01}'..='\u{0E2E}').contains(&c) || ('\u{0E40}'..='\u{0E44}').contains(&c);
    let idx: Vec<usize> = word.char_indices().map(|(i, _)| i).collect();
    for k in (2..idx.len().saturating_sub(1)).rev() {
        let (a, b) = word.split_at(idx[k]);
        if b.chars().next().is_some_and(starts_syllable)
            && !a
                .chars()
                .last()
                .is_some_and(|c| ('\u{0E40}'..='\u{0E44}').contains(&c))
            && dict.contains(a)
            && dict.contains(b)
            && thai_nlp_core::romanize(a) + &thai_nlp_core::romanize(b)
                == thai_nlp_core::romanize(word)
        {
            return vec![a, b];
        }
    }
    vec![word]
}

fn read_ner_corpus(path: &str) -> Vec<Vec<(String, String)>> {
    let text = fs::read_to_string(path).unwrap_or_else(|e| {
        eprintln!("error: cannot read {path}: {e}");
        process::exit(3);
    });
    parse_ner_tsv(&text).unwrap_or_else(|e| {
        eprintln!("error: {path}: {e}");
        process::exit(3);
    })
}

fn load_ner(path: &std::ffi::OsStr) -> NerTagger {
    NerTagger::load_from_file(path).unwrap_or_else(|e| {
        eprintln!(
            "error: cannot load NER model {}: {e}",
            path.to_string_lossy()
        );
        process::exit(3);
    })
}

fn cmd_ner_train(train: &str, out: &str, epochs: usize, log2: u32, clusters: Option<&str>) {
    let corpus = read_ner_corpus(train);
    let clusters = clusters.map_or_else(ClusterTable::default, |path| {
        let text = fs::read_to_string(path).unwrap_or_else(|e| {
            eprintln!("error: cannot read {path}: {e}");
            process::exit(3);
        });
        ClusterTable::parse(&text).unwrap_or_else(|e| {
            eprintln!("error: {path}: {e}");
            process::exit(3);
        })
    });
    let start = Instant::now();
    let model =
        NerTagger::train_with_clusters(&corpus, epochs, log2, clusters).unwrap_or_else(|e| {
            eprintln!("error: {e}");
            process::exit(3);
        });
    if let Err(e) = model.save_to_file(out) {
        eprintln!("error: cannot write {out}: {e}");
        process::exit(3);
    }
    println!(
        "trained on {} sentences, {} tags, {epochs} epochs in {:.1}s; saved {out}",
        corpus.len(),
        model.tags().len(),
        start.elapsed().as_secs_f64()
    );
}

fn cmd_ner_eval(model: &str, test: &str) {
    let m = load_ner(std::ffi::OsStr::new(model));
    let s = m.evaluate(&read_ner_corpus(test));
    println!(
        "precision {:.2}% recall {:.2}% F1 {:.2}% (correct {} / predicted {} / gold {})",
        s.precision * 100.0,
        s.recall * 100.0,
        s.f1 * 100.0,
        s.correct,
        s.predicted,
        s.gold
    );
}

fn cmd_ner(opts: &CmdOptions) {
    let text = resolve_input(opts).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        process::exit(1);
    });
    let Some(path) = env::var_os("THAI_NLP_NER_MODEL") else {
        eprintln!("error: set THAI_NLP_NER_MODEL to a model trained with ner-train");
        process::exit(3);
    };
    let model = load_ner(&path);
    let norm = normalize(&text);
    let tokens = Tokenizer::new().tokenize_normalized(norm.as_ref(), true);
    let entities = model.entities(&tokens);
    if opts.json {
        let items: Vec<String> = entities
            .iter()
            .map(|e| {
                format!(
                    "{{\"label\":{},\"text\":{},\"start\":{},\"end\":{}}}",
                    json_str(&e.label),
                    json_str(&tokens[e.start..e.end].concat()),
                    e.start,
                    e.end
                )
            })
            .collect();
        println!("[{}]", items.join(","));
    } else {
        for e in &entities {
            println!("{}\t{}", e.label, tokens[e.start..e.end].concat());
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("-V" | "--version") => println!("thai-nlp {VERSION}"),
        Some("-h" | "--help") | None => print_usage(),
        Some("tokenize") => {
            let opts = parse_options(args.get(2..).unwrap_or(&[]));
            cmd_tokenize(&opts);
        }
        Some("segment") => {
            let flag = |name: &str| {
                args.iter()
                    .position(|a| a == name)
                    .and_then(|i| args.get(i + 1))
                    .map(String::as_str)
            };
            cmd_segment(flag("--sep").unwrap_or(" "), flag("--style"));
        }
        Some("sent") => {
            let opts = parse_options(args.get(2..).unwrap_or(&[]));
            cmd_sent(&opts);
        }
        Some("soundex") => {
            let word = args.get(2).map(String::as_str).unwrap_or("");
            if word.is_empty() {
                print_usage();
            } else {
                println!("{} -> {}", word, lk82(word));
            }
        }
        Some("spell") => {
            let opts = parse_options(args.get(2..).unwrap_or(&[]));
            let text = resolve_input(&opts).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                process::exit(1);
            });
            if text.is_empty() {
                print_usage();
            } else {
                cmd_spell(&text);
            }
        }
        Some("num") => cmd_num(&args.get(2..).map(|a| a.join(" ")).unwrap_or_default()),
        Some("baht") => {
            let amount = args.get(2..).map(|a| a.join("")).unwrap_or_default();
            match bahttext(&amount) {
                Some(t) => println!("{t}"),
                None => {
                    eprintln!("error: not a non-negative amount: {amount}");
                    std::process::exit(3);
                }
            }
        }
        Some("date") => {
            let text = args.get(2..).map(|a| a.join(" ")).unwrap_or_default();
            match parse_thai_date(&text).and_then(|(y, m, d)| {
                format_thai_date(y, m, d).map(|f| format!("{f} ({y:04}-{m:02}-{d:02})"))
            }) {
                Some(out) => println!("{out}"),
                None => {
                    eprintln!("error: no valid Thai date in: {text}");
                    std::process::exit(3);
                }
            }
        }
        Some("pos-train") => match (args.get(2), args.get(3)) {
            (Some(train), Some(out)) => {
                let epochs = args.get(4).and_then(|e| e.parse().ok()).unwrap_or(10);
                cmd_pos_train(train, out, epochs);
            }
            _ => print_usage(),
        },
        Some("seg-train") => match (args.get(2), args.get(3)) {
            (Some(train), Some(out)) => {
                let epochs = args.get(4).and_then(|e| e.parse().ok()).unwrap_or(10);
                let buckets = args.get(5).and_then(|b| b.parse().ok()).unwrap_or(20);
                cmd_seg_train(train, out, epochs, buckets);
            }
            _ => print_usage(),
        },
        Some("sent-train") => match (args.get(2), args.get(3)) {
            (Some(train), Some(out)) => {
                let flag = |name: &str| {
                    args.iter()
                        .position(|a| a == name)
                        .and_then(|i| args.get(i + 1))
                        .map(String::as_str)
                };
                let mut pos = Vec::new();
                let mut skip = false;
                for a in args.iter().skip(4) {
                    if skip {
                        skip = false;
                    } else if a.starts_with("--") {
                        skip = true;
                    } else {
                        pos.push(a.as_str());
                    }
                }
                let epochs = pos.first().and_then(|e| e.parse().ok()).unwrap_or(10);
                let buckets = pos.get(1).and_then(|b| b.parse().ok()).unwrap_or(20);
                let threshold = flag("--threshold")
                    .and_then(|t| t.parse().ok())
                    .unwrap_or(0.0);
                cmd_sent_train(train, out, epochs, buckets, flag("--clusters"), threshold);
            }
            _ => print_usage(),
        },
        Some("bert-import") => match (args.get(2), args.get(3)) {
            (Some(dir), Some(out)) if args.iter().any(|a| a == "--seg") => {
                cmd_seg_import(dir, out, args.iter().any(|a| a == "--q8"));
            }
            (Some(dir), Some(out)) => {
                let opt = |name: &str| {
                    args.iter()
                        .position(|a| a == name)
                        .and_then(|i| args.get(i + 1))
                };
                let labels = opt("--labels").and_then(|v| v.parse().ok()).unwrap_or(1);
                let sentence = args.iter().any(|a| a == "--sentence").then(|| {
                    (
                        opt("--threshold")
                            .and_then(|v| v.parse().ok())
                            .unwrap_or(0.0),
                        opt("--window").and_then(|v| v.parse().ok()).unwrap_or(0),
                    )
                });
                cmd_bert_import(
                    dir,
                    out,
                    labels,
                    opt("--keep").map(String::as_str),
                    sentence,
                    args.iter().any(|a| a == "--q8"),
                    args.iter()
                        .any(|a| a == "--ner")
                        .then(|| opt("--label-names").map(String::as_str)),
                );
            }
            _ => print_usage(),
        },
        Some("sent-train-bert") => match (args.get(2), args.get(3), args.get(4)) {
            (Some(base), Some(train), Some(out)) => {
                let opt = |name: &str| {
                    args.iter()
                        .position(|a| a == name)
                        .and_then(|i| args.get(i + 1))
                };
                let num = |name: &str| opt(name).and_then(|v| v.parse::<f64>().ok());
                let mut tc = BertTrainConfig::default();
                if let Some(v) = num("--epochs") {
                    tc.epochs = v as usize;
                }
                if let Some(v) = num("--lr") {
                    tc.learning_rate = v as f32;
                }
                if let Some(v) = num("--head-lr") {
                    tc.head_learning_rate = v as f32;
                }
                if let Some(v) = num("--batch") {
                    tc.batch = v as usize;
                }
                if let Some(v) = num("--threads") {
                    tc.threads = v as usize;
                }
                let threshold = num("--threshold").unwrap_or(0.0) as f32;
                let window = num("--window").unwrap_or(0.0) as u32;
                let ckpt = opt("--checkpoint").map(String::as_str);
                if ckpt.is_some() {
                    tc.checkpoint_every = num("--checkpoint-every").unwrap_or(50.0) as usize;
                }
                cmd_sent_train_bert(
                    base,
                    train,
                    out,
                    opt("--partial").map(String::as_str),
                    tc,
                    (threshold, window),
                    ckpt,
                );
            }
            _ => print_usage(),
        },
        Some("bert-tokenize") => match args.get(2) {
            Some(model) => cmd_bert_tokenize(model),
            _ => print_usage(),
        },
        Some("bert-hidden") => match (args.get(2), args.get(3)) {
            (Some(model), Some(text)) => cmd_bert_hidden(model, text),
            _ => print_usage(),
        },
        Some("sent-train-nn") => match (args.get(2), args.get(3)) {
            (Some(train), Some(out)) => {
                let flag = |name: &str| {
                    args.iter()
                        .position(|a| a == name)
                        .and_then(|i| args.get(i + 1))
                        .and_then(|v| v.parse::<f64>().ok())
                };
                let mut tc = TrainConfig::default();
                let mut shape = CnnConfig::default();
                if let Some(v) = flag("--epochs") {
                    tc.epochs = v as usize;
                }
                if let Some(v) = flag("--lr") {
                    tc.learning_rate = v as f32;
                }
                if let Some(v) = flag("--pos-weight") {
                    tc.pos_weight = v as f32;
                }
                if let Some(v) = flag("--threads") {
                    tc.threads = v as usize;
                }
                if let Some(v) = flag("--dim") {
                    shape.dim = v as usize;
                }
                if let Some(v) = flag("--layers") {
                    shape.layers = v as usize;
                }
                if let Some(v) = flag("--max-len") {
                    tc.max_len = v as usize;
                }
                let threshold = flag("--threshold").unwrap_or(0.0) as f32;
                let dict_features = !args.iter().any(|a| a == "--chars-only");
                let partial = args
                    .iter()
                    .position(|a| a == "--partial")
                    .and_then(|i| args.get(i + 1))
                    .map(String::as_str);
                let window = flag("--window").unwrap_or(0.0) as u32;
                cmd_sent_train_nn(
                    train,
                    out,
                    shape,
                    partial,
                    dict_features,
                    tc,
                    (threshold, window),
                );
            }
            _ => print_usage(),
        },
        Some("pos-eval") => match (args.get(2), args.get(3)) {
            (Some(model), Some(test)) => cmd_pos_eval(model, test),
            _ => print_usage(),
        },
        Some("dialect") => {
            let opts = parse_options(args.get(2..).unwrap_or(&[]));
            cmd_dialect(&opts);
        }
        Some("romanize") => {
            let opts = parse_options(args.get(2..).unwrap_or(&[]));
            let text = resolve_input(&opts).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                process::exit(1);
            });
            let raw = args.iter().any(|a| a == "--raw");
            let lexicon_path = args
                .iter()
                .position(|a| a == "--lexicon")
                .and_then(|i| args.get(i + 1).cloned())
                .or_else(|| env::var("THAI_NLP_ROMAN_LEXICON").ok());
            let romanizer = match lexicon_path {
                Some(path) => {
                    let text = fs::read_to_string(&path).unwrap_or_else(|e| {
                        eprintln!("error: cannot read {path}: {e}");
                        process::exit(3);
                    });
                    Romanizer::with_lexicon(&text)
                }
                None => Romanizer::new(),
            };
            let mut tokenizer = Tokenizer::new();
            for line in text.lines() {
                let norm = normalize(line);
                let mut parts: Vec<String> = Vec::new();
                for chunk in norm.split_whitespace() {
                    if raw || romanizer.knows(chunk) {
                        parts.push(romanizer.word(chunk));
                        continue;
                    }
                    let words: Vec<String> = tokenizer
                        .tokenize_normalized(chunk, false)
                        .into_iter()
                        .map(str::to_owned)
                        .collect();
                    for w in &words {
                        if w == "ๆ" {
                            if let Some(prev) = parts.last().cloned() {
                                parts.push(prev);
                            }
                        } else if romanizer.knows(w) {
                            parts.push(romanizer.word(w));
                        } else {
                            for piece in split_compound(w, tokenizer.dict_mut()) {
                                parts.push(romanizer.word(piece));
                            }
                        }
                    }
                }
                println!("{}", parts.join(" "));
            }
        }
        Some("ner") => {
            let opts = parse_options(args.get(2..).unwrap_or(&[]));
            cmd_ner(&opts);
        }
        Some("ner-bert") => cmd_ner_bert(args.get(2..).unwrap_or(&[])),
        Some("seg-bert") => cmd_seg_bert(args.get(2..).unwrap_or(&[])),
        Some("ner-train") => match (args.get(2), args.get(3)) {
            (Some(train), Some(out)) => {
                let clusters = args
                    .iter()
                    .position(|a| a == "--clusters")
                    .and_then(|i| args.get(i + 1))
                    .map(String::as_str);
                let rest: Vec<&String> = args[4..]
                    .iter()
                    .filter(|a| a.parse::<u32>().is_ok())
                    .collect();
                let epochs = rest.first().and_then(|e| e.parse().ok()).unwrap_or(10);
                let log2 = rest.get(1).and_then(|b| b.parse().ok()).unwrap_or(18);
                cmd_ner_train(train, out, epochs, log2, clusters);
            }
            _ => print_usage(),
        },
        Some("ner-eval") => match (args.get(2), args.get(3)) {
            (Some(model), Some(test)) => cmd_ner_eval(model, test),
            _ => print_usage(),
        },
        Some("eval") => cmd_eval(),
        Some("bench") => cmd_bench(),
        Some("bench-corpus") => {
            if let (Some(dict_path), Some(text_path)) = (args.get(2), args.get(3)) {
                let iters = args
                    .get(4)
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(500);
                let dump_path = args.get(5).map(String::as_str);
                cmd_bench_corpus(dict_path, text_path, iters, dump_path);
            } else {
                print_usage();
            }
        }
        Some(unknown) => {
            eprintln!("error: unknown command '{unknown}'");
            print_usage();
            process::exit(1);
        }
    }
}
