//! Example: Gradient descent optimization
//!
//! Run with: cargo run --example gradient_descent_demo

use rust_math_ai::optimization::gradient_descent::gradient_descent;

fn main() {
    println!("=== Gradient Descent Example ===\n");

    // Example 1: Minimize f(x) = x^2
    println!("Example 1: Minimize f(x) = x²");
    let gradient_fn = |x: &[f64]| vec![2.0 * x[0]];

    let initial = vec![10.0];
    let result = gradient_descent(initial, gradient_fn, 0.1, 100);

    println!("  Starting point: x = 10.0");
    println!("  After 100 iterations: x = {:.6}", result[0]);
    println!("  (Should converge to 0)\n");

    // Example 2: Minimize f(x, y) = x^2 + y^2
    println!("Example 2: Minimize f(x,y) = x² + y²");
    let gradient_fn_2d = |p: &[f64]| vec![2.0 * p[0], 2.0 * p[1]];

    let initial = vec![5.0, -3.0];
    let result = gradient_descent(initial, gradient_fn_2d, 0.1, 100);

    println!("  Starting point: (x, y) = (5.0, -3.0)");
    println!("  After 100 iterations: (x, y) = ({:.6}, {:.6})", result[0], result[1]);
    println!("  (Should converge to (0, 0))\n");

    // Example 3: Different learning rates
    println!("Example 3: Effect of learning rate on convergence");
    let learning_rates = vec![0.01, 0.1, 0.5];

    for &lr in &learning_rates {
        let initial = vec![10.0];
        let result = gradient_descent(initial, |x: &[f64]| vec![2.0 * x[0]], lr, 50);
        println!("  Learning rate {:.2}: Final x = {:.6}", lr, result[0]);
    }
}
