//! Evaluation metrics for machine learning

/// Computes accuracy for classification
pub fn accuracy(predictions: &[usize], targets: &[usize]) -> f64 {
    assert_eq!(predictions.len(), targets.len(), "Arrays must have same length");

    let correct = predictions
        .iter()
        .zip(targets.iter())
        .filter(|(p, t)| p == t)
        .count();

    correct as f64 / predictions.len() as f64
}

/// Computes Mean Absolute Error
pub fn mae(predictions: &[f64], targets: &[f64]) -> f64 {
    assert_eq!(predictions.len(), targets.len(), "Arrays must have same length");

    predictions
        .iter()
        .zip(targets.iter())
        .map(|(p, t)| (p - t).abs())
        .sum::<f64>()
        / predictions.len() as f64
}

/// Computes Root Mean Squared Error
pub fn rmse(predictions: &[f64], targets: &[f64]) -> f64 {
    assert_eq!(predictions.len(), targets.len(), "Arrays must have same length");

    let mse = predictions
        .iter()
        .zip(targets.iter())
        .map(|(p, t)| (p - t).powi(2))
        .sum::<f64>()
        / predictions.len() as f64;

    mse.sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_accuracy() {
        let predictions = vec![0, 1, 2, 1];
        let targets = vec![0, 1, 1, 1];
        let acc = accuracy(&predictions, &targets);
        assert_eq!(acc, 0.75); // 3 out of 4 correct
    }

    #[test]
    fn test_mae() {
        let predictions = vec![1.0, 2.0, 3.0];
        let targets = vec![1.0, 2.0, 3.0];
        let error = mae(&predictions, &targets);
        assert!(error.abs() < 1e-10);
    }
}
