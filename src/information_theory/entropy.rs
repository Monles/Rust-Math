//! Entropy and related measures

/// Computes Shannon entropy: H(X) = -Σ P(x) log₂(P(x))
pub fn entropy(probabilities: &[f64]) -> f64 {
    probabilities
        .iter()
        .filter(|&&p| p > 0.0)
        .map(|&p| -p * p.log2())
        .sum()
}

/// Computes cross-entropy: H(P, Q) = -Σ P(x) log(Q(x))
/// Used as loss function in classification
pub fn cross_entropy(true_probs: &[f64], pred_probs: &[f64]) -> f64 {
    assert_eq!(
        true_probs.len(),
        pred_probs.len(),
        "Probability distributions must have same length"
    );

    true_probs
        .iter()
        .zip(pred_probs.iter())
        .filter(|(_, &q)| q > 0.0)
        .map(|(&p, &q)| -p * q.ln())
        .sum()
}

/// Computes binary cross-entropy for binary classification
pub fn binary_cross_entropy(y_true: &[f64], y_pred: &[f64]) -> f64 {
    assert_eq!(y_true.len(), y_pred.len(), "Arrays must have same length");

    y_true
        .iter()
        .zip(y_pred.iter())
        .map(|(&y, &p)| {
            let p_clipped = p.max(1e-15).min(1.0 - 1e-15); // Prevent log(0)
            -y * p_clipped.ln() - (1.0 - y) * (1.0 - p_clipped).ln()
        })
        .sum::<f64>()
        / y_true.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_entropy() {
        // Uniform distribution has maximum entropy
        let uniform = vec![0.25, 0.25, 0.25, 0.25];
        let h = entropy(&uniform);
        assert!((h - 2.0).abs() < 1e-10); // log₂(4) = 2

        // Deterministic distribution has zero entropy
        let deterministic = vec![1.0, 0.0, 0.0, 0.0];
        let h = entropy(&deterministic);
        assert!(h < 1e-10);
    }

    #[test]
    fn test_binary_cross_entropy() {
        let y_true = vec![1.0, 0.0, 1.0];
        let y_pred = vec![0.9, 0.1, 0.8];
        let loss = binary_cross_entropy(&y_true, &y_pred);
        assert!(loss > 0.0);
    }
}
