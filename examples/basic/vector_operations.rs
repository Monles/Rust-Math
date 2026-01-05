//! Example: Basic vector operations
//!
//! Run with: cargo run --example vector_operations

use rust_math_ai::linear_algebra::Vector;

fn main() {
    println!("=== Vector Operations Example ===\n");

    // Create vectors
    let v1 = Vector::new(vec![1.0, 2.0, 3.0]);
    let v2 = Vector::new(vec![4.0, 5.0, 6.0]);

    println!("Vector 1: {:?}", v1);
    println!("Vector 2: {:?}", v2);

    // Dot product
    let dot = v1.dot(&v2);
    println!("\nDot product: {}", dot);

    // Norm (length)
    let norm1 = v1.norm();
    let norm2 = v2.norm();
    println!("Norm of v1: {}", norm1);
    println!("Norm of v2: {}", norm2);

    // Addition
    let v3 = v1.clone() + v2.clone();
    println!("\nv1 + v2 = {:?}", v3);

    // Scalar multiplication
    let v4 = v1.clone() * 2.0;
    println!("v1 * 2 = {:?}", v4);

    // Normalization
    let v5 = v1.normalize();
    println!("\nNormalized v1: {:?}", v5);
    println!("Norm of normalized v1: {}", v5.norm());
}
