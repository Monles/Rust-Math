//! Example: Information theory concepts
//!
//! Run with: cargo run --example information_theory_demo

use rust_math_ai::information_theory::{entropy, cross_entropy, kl_divergence};

fn main() {
    println!("=== Information Theory Example ===\n");

    // Entropy example
    println!("Shannon Entropy:");

    let uniform = vec![0.25, 0.25, 0.25, 0.25];
    let skewed = vec![0.7, 0.2, 0.05, 0.05];
    let deterministic = vec![1.0, 0.0, 0.0, 0.0];

    println!("  Uniform distribution: {:.4} bits", entropy(&uniform));
    println!("  Skewed distribution:  {:.4} bits", skewed);
    println!("  Deterministic:        {:.4} bits", entropy(&deterministic));

    println!("\n(Higher entropy = more uncertainty)");

    // Cross-entropy example
    println!("\n=== Cross-Entropy Loss ===");
    let true_dist = vec![1.0, 0.0, 0.0];
    let pred_dist1 = vec![0.9, 0.05, 0.05];
    let pred_dist2 = vec![0.4, 0.3, 0.3];

    let ce1 = cross_entropy(&true_dist, &pred_dist1);
    let ce2 = cross_entropy(&true_dist, &pred_dist2);

    println!("  Good prediction loss: {:.4}", ce1);
    println!("  Poor prediction loss: {:.4}", ce2);

    // KL Divergence example
    println!("\n=== KL Divergence ===");
    let p = vec![0.5, 0.5];
    let q1 = vec![0.5, 0.5];
    let q2 = vec![0.8, 0.2];

    println!("  KL(P||P) = {:.4} (should be 0)", kl_divergence(&p, &q1));
    println!("  KL(P||Q) = {:.4}", kl_divergence(&p, &q2));
}
