//! Basic gradient descent implementation

/// Performs gradient descent optimization
///
/// # Arguments
/// * `initial_params` - Starting point
/// * `gradient_fn` - Function that computes gradient at given point
/// * `learning_rate` - Step size
/// * `iterations` - Number of iterations
///
/// # Returns
/// Optimized parameters
pub fn gradient_descent<F>(
    mut params: Vec<f64>,
    gradient_fn: F,
    learning_rate: f64,
    iterations: usize,
) -> Vec<f64>
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    for _ in 0..iterations {
        let gradient = gradient_fn(&params);
        for (param, grad) in params.iter_mut().zip(gradient.iter()) {
            *param -= learning_rate * grad;
        }
    }
    params
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gradient_descent() {
        // Minimize f(x) = x^2, gradient = 2x
        let gradient_fn = |x: &[f64]| vec![2.0 * x[0]];
        let result = gradient_descent(vec![5.0], gradient_fn, 0.1, 100);
        assert!(result[0].abs() < 0.1); // Should converge near 0
    }
}
