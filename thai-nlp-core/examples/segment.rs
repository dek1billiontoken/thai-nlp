//! Segments stdin line by line and prints tokens joined by `|`, one line per
//! input line; the segmentation time (excluding I/O and dictionary load) goes
//! to stderr. Used by `bench/compare.py`.
//!
//! cargo run --release -p thai-nlp-core --example segment [DICT] < input.txt
//!
//! With DICT (one word per line), that list replaces the built-in dictionary.

use std::io::{self, BufRead, Write};
use std::time::Instant;

use thai_nlp_core::Tokenizer;
use thai_nlp_dict::Trie;

fn main() -> io::Result<()> {
    let load = Instant::now();
    let tokenizer = match std::env::args().nth(1) {
        Some(path) => Tokenizer::with_dict(Trie::from_file(path)?),
        None => Tokenizer::new(),
    };
    let load_ms = load.elapsed().as_secs_f64() * 1e3;
    let lines: Vec<String> = io::stdin().lock().lines().collect::<io::Result<_>>()?;
    let start = Instant::now();
    let out: Vec<String> = lines
        .iter()
        .map(|l| tokenizer.tokenize(l, true).join("|"))
        .collect();
    let seg_ms = start.elapsed().as_secs_f64() * 1e3;
    let mut stdout = io::stdout().lock();
    for l in out {
        writeln!(stdout, "{l}")?;
    }
    eprintln!("load_ms={load_ms:.2} seg_ms={seg_ms:.2}");
    Ok(())
}
