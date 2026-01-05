//! Activation functions for neural networks

/// Trait for activation functions
pub trait Activation {
    /// Forward pass
    fn forward(&self, x: f64) -> f64;

    /// Derivative for backpropagation
    fn derivative(&self, x: f64) -> f64;

    /// Name of the activation function
    fn name(&self) -> &str;
}

/// ReLU (Rectified Linear Unit): max(0, x)
pub struct ReLU;

impl Activation for ReLU {
    fn forward(&self, x: f64) -> f64 {
        x.max(0.0)
    }

    fn derivative(&self, x: f64) -> f64 {
        if x > 0.0 { 1.0 } else { 0.0 }
    }

    fn name(&self) -> &str {
        "ReLU"
    }
}

/// Sigmoid: 1 / (1 + e^(-x))
pub struct Sigmoid;

impl Activation for Sigmoid {
    fn forward(&self, x: f64) -> f64 {
        1.0 / (1.0 + (-x).exp())
    }

    fn derivative(&self, x: f64) -> f64 {
        let s = self.forward(x);
        s * (1.0 - s)
    }

    fn name(&self) -> &str {
        "Sigmoid"
    }
}

/// Tanh: (e^x - e^(-x)) / (e^x + e^(-x))
pub struct Tanh;

impl Activation for Tanh {
    fn forward(&self, x: f64) -> f64 {
        x.tanh()
    }

    fn derivative(&self, x: f64) -> f64 {
        let t = x.tanh();
        1.0 - t * t
    }

    fn name(&self) -> &str {
        "Tanh"
    }
}

/// Leaky ReLU: max(alpha * x, x)
pub struct LeakyReLU {
    alpha: f64,
}

impl LeakyReLU {
    /// Creates a new Leaky ReLU with given alpha
    pub fn new(alpha: f64) -> Self {
        Self { alpha }
    }
}

impl Activation for LeakyReLU {
    fn forward(&self, x: f64) -> f64 {
        if x > 0.0 { x } else { self.alpha * x }
    }

    fn derivative(&self, x: f64) -> f64 {
        if x > 0.0 { 1.0 } else { self.alpha }
    }

    fn name(&self) -> &str {
        "LeakyReLU"
    }
}

/// Softmax activation (for multi-class classification)
/// Applied to vectors rather than individual values
pub fn softmax(inputs: &[f64]) -> Vec<f64> {
    let max_val = inputs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = inputs.iter().map(|&x| (x - max_val).exp()).collect();
    let sum: f64 = exps.iter().sum();
    exps.iter().map(|&x| x / sum).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_relu() {
        let relu = ReLU;
        assert_eq!(relu.forward(5.0), 5.0);
        assert_eq!(relu.forward(-3.0), 0.0);
        assert_eq!(relu.derivative(5.0), 1.0);
        assert_eq!(relu.derivative(-3.0), 0.0);
    }

    #[test]
    fn test_sigmoid() {
        let sigmoid = Sigmoid;
        assert!((sigmoid.forward(0.0) - 0.5).abs() < 1e-10);
        assert!(sigmoid.forward(100.0) > 0.99);
        assert!(sigmoid.forward(-100.0) < 0.01);
    }

    #[test]
    fn test_softmax() {
        let inputs = vec![1.0, 2.0, 3.0];
        let output = softmax(&inputs);
        let sum: f64 = output.iter().sum();
        assert!((sum - 1.0).abs() < 1e-10); // Should sum to 1
        assert!(output[2] > output[1]); // Highest input should have highest output
    }
}
