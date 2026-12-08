//! Zero-dependency CLI (`thai-nlp`) for Thai NLP tokenization, regional dialect analysis,
//! JSON piping, evaluation, and `std::time::Instant` benchmarks.

use std::env;
use std::fs;
use std::io::{self, Read};
use std::process;
use std::time::Instant;

use thai_nlp_core::{
    evaluate_corpus, lk82, normalize, sent_tokenize, tcc_iter, DetectedDialect, Dialect,
    DialectAnalyzer, PosTagger, Stopwords, Tokenizer,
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
    println!("  tokenize <text | ->                Normalize, segment, filter stopwords, and POS-tag");
    println!("  sent <text | ->                    Split text into Thai sentences");
    println!("  soundex <word>                     Compute Thai Soundex LK82 code");
    println!("  dialect <text | ->                 Detect regional dialect (Isan/Northern/Southern) & translate");
    println!("  eval                               Run F1-Score segmentation evaluation");
    println!("  bench                              Run built-in std::time::Instant benchmark");
    println!("  bench-corpus <dict> <text> [iters] Benchmark newmm on external dictionary & text file");
    println!();
    println!("OPTIONS (for tokenize, sent, dialect):");
    println!("  --json                             Output machine-readable JSON (ideal for jq / pipelines)");
    println!("  --file <path>                      Read input text from a UTF-8 file");
    println!("  --dict <path>                      Load custom dictionary file (1 word per line, tokenize)");
    println!("  --dialect                          Include Isan/Northern/Southern words in tokenizer");
    println!("  -V, --version                      Print version");
    println!("  -h, --help                         Print this help message");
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
    text_parts: Vec<String>,
}

fn parse_options(args: &[String]) -> CmdOptions {
    let mut opts = CmdOptions {
        json: false,
        with_dialect: false,
        dict_path: None,
        file_path: None,
        text_parts: Vec::new(),
    };

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => opts.json = true,
            "--dialect" => opts.with_dialect = true,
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
    let tagger = PosTagger::default_thai();

    let norm = normalize(&text);
    let tokens = tokenizer.tokenize_normalized(norm.as_ref(), false);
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

    let sentences = sent_tokenize(&text);
    if opts.json {
        println!("{{\"sentences\":{}}}", json_str_array(&sentences));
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
            vec!["ดู", "ที่", "https://rust-lang.org", "ราคา", "1,250.50", "บาท", "🚀"],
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
        "ข่อยบ่ฮู้ว่าเจ้าเฮ็ดหยัง แซ่บหลายเด้อ เปิ้นไปแอ่วกาด กิ๋นข้าวลำแต้ๆ โหม๋เราไปหลาด หรอยจังฮู้ "
            .repeat(6);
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

    run_bench("tcc_iter", sample.len(), iters, || tcc_iter(&sample).count()).print();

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

fn main() {
    let args: Vec<String> = env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("-V" | "--version") => println!("thai-nlp {VERSION}"),
        Some("-h" | "--help") | None => print_usage(),
        Some("tokenize") => {
            let opts = parse_options(args.get(2..).unwrap_or(&[]));
            cmd_tokenize(&opts);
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
        Some("dialect") => {
            let opts = parse_options(args.get(2..).unwrap_or(&[]));
            cmd_dialect(&opts);
        }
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
