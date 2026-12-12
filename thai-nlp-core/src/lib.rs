//! Core Thai NLP engine written in pure Rust (`std` only).

pub mod bert;
pub mod dialect;
pub mod error;
pub mod eval;
pub mod json;
pub mod ner;
pub mod ner_bert;
pub mod nn;
pub mod normalizer;
pub mod numbers;
pub mod pos_tagger;
pub mod romanize;
pub mod seg_bert;
pub mod segmenter;
pub mod sent_bert;
pub mod sent_model;
pub mod sent_nn;
pub mod sent_tokenize;
pub mod soundex;
pub mod spell;
pub mod spm;
pub mod stopwords;
pub mod tcc;
pub mod thaidate;
pub mod tokenizer;

pub use bert::{Bert, BertConfig, BertTrainConfig};
pub use dialect::{lookup_central, DetectedDialect, DialectAnalyzer, DialectReport, DialectScores};
pub use error::{Error, Result};
pub use eval::{evaluate_corpus, evaluate_segmentation, EvalMetrics};
pub use ner::{
    bio_entities, ner_scores, parse_ner_tsv, ClusterTable, Entity, NerScores, NerTagger,
};
pub use ner_bert::{NerBert, NerEnsemble, NerSpan};
pub use nn::{CharCnn, CnnConfig, TrainConfig};
pub use normalizer::normalize;
pub use numbers::{
    arabic_digits_to_thai, bahttext, int_to_thaiword, num_to_thaiword, thai_digits_to_arabic,
    thaiword_to_num,
};
pub use pos_tagger::{parse_conllu, PosTag, PosTagger};
pub use romanize::{romanize, romanize_words, Romanizer};
pub use seg_bert::{SegBert, SegEnsemble};
pub use segmenter::{parse_conllu_words, Segmenter};
pub use sent_bert::SentenceBert;
pub use sent_model::{parse_sentence_docs, SentenceSegmenter};
pub use sent_nn::SentenceNet;
pub use sent_tokenize::sent_tokenize;
pub use soundex::{is_similar_sound, lk82};
pub use spell::{Misspelling, SpellChecker};
pub use spm::Unigram;
pub use stopwords::Stopwords;
pub use tcc::{tcc_boundaries, tcc_iter, TccIter};
pub use thai_nlp_dict::Dialect;
pub use thaidate::{be_to_ce, ce_to_be, format_thai_date, parse_thai_date};
pub use tokenizer::Tokenizer;
