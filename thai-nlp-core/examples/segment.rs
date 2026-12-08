//! Segments stdin line by line and prints tokens joined by `|`, one line per
//! input line; the segmentation time (excluding I/O and dictionary load) goes
//! to stderr. Used by `bench/compare.py`.
//!
//! cargo run --release -p thai-nlp-core --example segment [--model M] [DICT] < input.txt
//!
//! With `--model M`, the learned segmenter model M (see `seg-train`) is used.
//! With DICT (one word per line), that list replaces the built-in dictionary.

use std::io::{self, BufRead, Write};
use std::time::Instant;

use thai_nlp_core::{Segmenter, Tokenizer};
use thai_nlp_dict::Trie;

fn main() -> io::Result<()> {
    let load = Instant::now();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (model, dict) = match args.first().map(String::as_str) {
        Some("--model") => (args.get(1).cloned(), args.get(2).cloned()),
        _ => (None, args.first().cloned()),
    };
    let tokenizer = match dict {
        Some(path) => Tokenizer::with_dict(Trie::from_file(path)?),
        None => Tokenizer::new(),
    };
    let segmenter = match model {
        Some(path) => {
            let bytes = std::fs::read(path)?;
            Some(Segmenter::from_bytes_with(&bytes, tokenizer.clone()).map_err(io::Error::other)?)
        }
        None => None,
    };
    let load_ms = load.elapsed().as_secs_f64() * 1e3;
    let lines: Vec<String> = io::stdin().lock().lines().collect::<io::Result<_>>()?;
    let start = Instant::now();
    let out: Vec<String> = lines
        .iter()
        .map(|l| match &segmenter {
            Some(seg) => seg.segment(l, true).join("|"),
            None => tokenizer.tokenize(l, true).join("|"),
        })
        .collect();
    let seg_ms = start.elapsed().as_secs_f64() * 1e3;
    let mut stdout = io::stdout().lock();
    for l in out {
        writeln!(stdout, "{l}")?;
    }
    eprintln!("load_ms={load_ms:.2} seg_ms={seg_ms:.2}");
    Ok(())
}
