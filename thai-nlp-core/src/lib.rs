//! Core Thai NLP engine written in pure Rust (`std` only).

pub mod dialect;
pub mod error;
pub mod eval;
pub mod normalizer;
pub mod pos_tagger;
pub mod sent_tokenize;
pub mod soundex;
pub mod stopwords;
pub mod tcc;
pub mod tokenizer;

pub use dialect::{lookup_central, DetectedDialect, DialectAnalyzer, DialectReport, DialectScores};
pub use error::{Error, Result};
pub use eval::{evaluate_corpus, evaluate_segmentation, EvalMetrics};
pub use normalizer::normalize;
pub use pos_tagger::{PosTag, PosTagger};
pub use sent_tokenize::sent_tokenize;
pub use soundex::{is_similar_sound, lk82};
pub use stopwords::Stopwords;
pub use tcc::{tcc_boundaries, tcc_iter, TccIter};
pub use thai_nlp_dict::Dialect;
pub use tokenizer::Tokenizer;
