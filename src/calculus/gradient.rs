//! Gradient computation utilities

/// Computes numerical gradient using finite differences
/// f'(x) ≈ (f(x + h) - f(x - h)) / (2h)
pub fn compute_gradient<F>(f: F, x: f64, h: f64) -> f64
where
    F: Fn(f64) -> f64,
{
    (f(x + h) - f(x - h)) / (2.0 * h)
}

/// Computes gradient of multivariate function
pub fn compute_gradient_vec<F>(f: F, x: &[f64], h: f64) -> Vec<f64>
where
    F: Fn(&[f64]) -> f64,
{
    let mut gradient = vec![0.0; x.len()];
    let mut x_plus = x.to_vec();
    let mut x_minus = x.to_vec();

    for i in 0..x.len() {
        x_plus[i] = x[i] + h;
        x_minus[i] = x[i] - h;

        gradient[i] = (f(&x_plus) - f(&x_minus)) / (2.0 * h);

        x_plus[i] = x[i];
        x_minus[i] = x[i];
    }

    gradient
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gradient_simple() {
        // f(x) = x^2, f'(x) = 2x
        let f = |x: f64| x * x;
        let grad = compute_gradient(f, 3.0, 1e-5);
        assert!((grad - 6.0).abs() < 1e-3); // Should be close to 6.0
    }

    #[test]
    fn test_gradient_multivariate() {
        // f(x, y) = x^2 + y^2, gradient = [2x, 2y]
        let f = |x: &[f64]| x[0] * x[0] + x[1] * x[1];
        let grad = compute_gradient_vec(f, &[3.0, 4.0], 1e-5);
        assert!((grad[0] - 6.0).abs() < 1e-3);
        assert!((grad[1] - 8.0).abs() < 1e-3);
    }
}
