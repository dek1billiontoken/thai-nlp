//! Segmentation accuracy evaluation metrics (Precision, Recall, and F1-Score).

use std::collections::HashSet;
use std::fmt;

/// Span-level evaluation metrics for Thai word segmentation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EvalMetrics {
    /// Exact span matches between predicted and gold segmentation.
    pub true_positives: usize,
    /// Total number of predicted tokens.
    pub predicted_count: usize,
    /// Total number of gold-standard tokens.
    pub gold_count: usize,
    /// Precision = TP / predicted_count.
    pub precision: f64,
    /// Recall = TP / gold_count.
    pub recall: f64,
    /// Harmonic mean of precision and recall.
    pub f1: f64,
}

impl EvalMetrics {
    /// Constructs metrics from raw TP, predicted, and gold counts.
    #[must_use]
    pub fn from_counts(true_positives: usize, predicted_count: usize, gold_count: usize) -> Self {
        let precision = if predicted_count == 0 {
            if gold_count == 0 {
                1.0
            } else {
                0.0
            }
        } else {
            true_positives as f64 / predicted_count as f64
        };

        let recall = if gold_count == 0 {
            if predicted_count == 0 {
                1.0
            } else {
                0.0
            }
        } else {
            true_positives as f64 / gold_count as f64
        };

        let f1 = if precision + recall == 0.0 {
            0.0
        } else {
            2.0 * precision * recall / (precision + recall)
        };

        Self {
            true_positives,
            predicted_count,
            gold_count,
            precision,
            recall,
            f1,
        }
    }
}

impl fmt::Display for EvalMetrics {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Precision: {:.2}% | Recall: {:.2}% | F1: {:.2}% (TP={}/{}, Gold={})",
            self.precision * 100.0,
            self.recall * 100.0,
            self.f1 * 100.0,
            self.true_positives,
            self.predicted_count,
            self.gold_count
        )
    }
}

/// Converts a slice of token strings into a set of `(start_char, end_char)` spans.
fn to_char_spans(tokens: &[&str]) -> HashSet<(usize, usize)> {
    let mut spans = HashSet::with_capacity(tokens.len());
    let mut offset = 0usize;
    for &tok in tokens {
        let len = tok.chars().count();
        spans.insert((offset, offset + len));
        offset += len;
    }
    spans
}

/// Evaluates predicted word segmentation against a gold-standard token slice
/// using exact character-offset span matching.
#[must_use]
pub fn evaluate_segmentation(predicted: &[&str], gold: &[&str]) -> EvalMetrics {
    let pred_spans = to_char_spans(predicted);
    let gold_spans = to_char_spans(gold);
    let tp = pred_spans.intersection(&gold_spans).count();
    EvalMetrics::from_counts(tp, predicted.len(), gold.len())
}

/// Evaluates micro-averaged Precision, Recall, and F1-Score across multiple sentences.
#[must_use]
pub fn evaluate_corpus(pairs: &[(&[&str], &[&str])]) -> EvalMetrics {
    let mut total_tp = 0usize;
    let mut total_pred = 0usize;
    let mut total_gold = 0usize;

    for &(pred, gold) in pairs {
        let m = evaluate_segmentation(pred, gold);
        total_tp += m.true_positives;
        total_pred += m.predicted_count;
        total_gold += m.gold_count;
    }

    EvalMetrics::from_counts(total_tp, total_pred, total_gold)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_match_scores_one() {
        let gold = ["ฉัน", "กิน", "ข้าว", "ที่", "บ้าน"];
        let m = evaluate_segmentation(&gold, &gold);
        assert_eq!(m.true_positives, 5);
        assert!((m.f1 - 1.0).abs() < 1e-12);
    }

    #[test]
    fn partial_match_computes_precision_recall_f1() {
        // Gold: ฉัน | กิน | ข้าว | ที่ | บ้าน (5)
        // Pred: ฉัน | กิน | ข้าว | ที่บ้าน (4) -> TP = 3
        let pred = ["ฉัน", "กิน", "ข้าว", "ที่บ้าน"];
        let gold = ["ฉัน", "กิน", "ข้าว", "ที่", "บ้าน"];
        let m = evaluate_segmentation(&pred, &gold);
        assert_eq!(m.true_positives, 3);
        assert!((m.precision - 0.75).abs() < 1e-12);
        assert!((m.recall - 0.60).abs() < 1e-12);
        let expected_f1 = 2.0 * 0.75 * 0.60 / (0.75 + 0.60);
        assert!((m.f1 - expected_f1).abs() < 1e-12);
    }

    #[test]
    fn handles_empty_inputs_without_nan() {
        let m = evaluate_segmentation(&[], &[]);
        assert!((m.f1 - 1.0).abs() < 1e-12);

        let m2 = evaluate_segmentation(&[], &["ก"]);
        assert!((m2.f1 - 0.0).abs() < 1e-12);
    }
}
