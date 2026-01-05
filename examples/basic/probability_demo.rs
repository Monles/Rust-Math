//! Example: Probability distributions and Bayesian reasoning
//!
//! Run with: cargo run --example probability_demo

use rust_math_ai::probability::{Distribution, Normal, Bernoulli};
use rust_math_ai::probability::bayesian::bayes_theorem;

fn main() {
    println!("=== Probability and Statistics Example ===\n");

    // Normal distribution
    println!("Normal Distribution (μ=0, σ=1):");
    let normal = Normal::new(0.0, 1.0);
    println!("  Mean: {}", normal.mean());
    println!("  Variance: {}", normal.variance());
    println!("  PDF at x=0: {}", normal.pdf(0.0));
    println!("  Sample: {}", normal.sample());

    // Bernoulli distribution
    println!("\nBernoulli Distribution (p=0.7):");
    let bernoulli = Bernoulli::new(0.7);
    println!("  Mean: {}", bernoulli.mean());
    println!("  Variance: {}", bernoulli.variance());
    println!("  Samples: {:?}", (0..10).map(|_| bernoulli.sample()).collect::<Vec<_>>());

    // Bayesian inference example
    println!("\n=== Bayesian Inference Example ===");
    println!("Medical Test Scenario:");
    println!("  - 1% of population has disease (prior)");
    println!("  - Test is 95% accurate for sick people (likelihood)");
    println!("  - Overall positive test rate: 5.94% (evidence)");

    let prior = 0.01;
    let likelihood = 0.95;
    let evidence = 0.0594;

    let posterior = bayes_theorem(prior, likelihood, evidence);
    println!("\nProbability of having disease given positive test: {:.2}%", posterior * 100.0);
}
