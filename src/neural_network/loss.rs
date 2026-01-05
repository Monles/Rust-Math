//! Loss functions for neural networks

use crate::linear_algebra::Vector;

/// Trait for loss functions
pub trait LossFunction {
    /// Compute loss
    fn compute(&self, predicted: &Vector, target: &Vector) -> f64;

    /// Compute gradient of loss with respect to predictions
    fn gradient(&self, predicted: &Vector, target: &Vector) -> Vector;

    /// Name of the loss function
    fn name(&self) -> &str;
}

/// Mean Squared Error loss
pub struct MSELoss;

impl LossFunction for MSELoss {
    fn compute(&self, predicted: &Vector, target: &Vector) -> f64 {
        assert_eq!(predicted.len(), target.len(), "Dimension mismatch");

        let mut sum = 0.0;
        for i in 0..predicted.len() {
            let diff = predicted[i] - target[i];
            sum += diff * diff;
        }
        sum / predicted.len() as f64
    }

    fn gradient(&self, predicted: &Vector, target: &Vector) -> Vector {
        assert_eq!(predicted.len(), target.len(), "Dimension mismatch");

        let scale = 2.0 / predicted.len() as f64;
        Vector::new(
            (0..predicted.len())
                .map(|i| scale * (predicted[i] - target[i]))
                .collect()
        )
    }

    fn name(&self) -> &str {
        "MSE"
    }
}

/// Cross-Entropy loss for classification
pub struct CrossEntropyLoss;

impl LossFunction for CrossEntropyLoss {
    fn compute(&self, predicted: &Vector, target: &Vector) -> f64 {
        assert_eq!(predicted.len(), target.len(), "Dimension mismatch");

        let mut loss = 0.0;
        for i in 0..predicted.len() {
            let p = predicted[i].max(1e-15).min(1.0 - 1e-15); // Clip to avoid log(0)
            loss -= target[i] * p.ln();
        }
        loss
    }

    fn gradient(&self, predicted: &Vector, target: &Vector) -> Vector {
        assert_eq!(predicted.len(), target.len(), "Dimension mismatch");

        Vector::new(
            (0..predicted.len())
                .map(|i| {
                    let p = predicted[i].max(1e-15).min(1.0 - 1e-15);
                    -target[i] / p
                })
                .collect()
        )
    }

    fn name(&self) -> &str {
        "CrossEntropy"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mse_loss() {
        let mse = MSELoss;
        let predicted = Vector::new(vec![1.0, 2.0, 3.0]);
        let target = Vector::new(vec![1.0, 2.0, 3.0]);
        let loss = mse.compute(&predicted, &target);
        assert!(loss.abs() < 1e-10); // Should be 0 for perfect prediction
    }

    #[test]
    fn test_cross_entropy_loss() {
        let ce = CrossEntropyLoss;
        let predicted = Vector::new(vec![0.7, 0.2, 0.1]);
        let target = Vector::new(vec![1.0, 0.0, 0.0]);
        let loss = ce.compute(&predicted, &target);
        assert!(loss > 0.0);
    }
}
