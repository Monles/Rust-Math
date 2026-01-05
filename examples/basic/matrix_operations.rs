//! Example: Basic matrix operations
//!
//! Run with: cargo run --example matrix_operations

use rust_math_ai::linear_algebra::Matrix;

fn main() {
    println!("=== Matrix Operations Example ===\n");

    // Create matrices
    let m1 = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
    let m2 = Matrix::new(2, 2, vec![5.0, 6.0, 7.0, 8.0]);

    println!("Matrix 1:");
    print_matrix(&m1);

    println!("\nMatrix 2:");
    print_matrix(&m2);

    // Matrix multiplication
    let m3 = m1.matmul(&m2);
    println!("\nMatrix 1 × Matrix 2:");
    print_matrix(&m3);

    // Transpose
    let m1_t = m1.transpose();
    println!("\nTranspose of Matrix 1:");
    print_matrix(&m1_t);

    // Identity matrix
    let identity = Matrix::identity(3);
    println!("\n3×3 Identity Matrix:");
    print_matrix(&identity);

    // Matrix addition
    let m4 = m1.clone() + m2.clone();
    println!("\nMatrix 1 + Matrix 2:");
    print_matrix(&m4);

    // Scalar multiplication
    let m5 = m1 * 2.0;
    println!("\nMatrix 1 × 2:");
    print_matrix(&m5);
}

fn print_matrix(m: &Matrix) {
    for i in 0..m.rows() {
        print!("  [");
        for j in 0..m.cols() {
            print!("{:6.2}", m.get(i, j));
            if j < m.cols() - 1 {
                print!(" ");
            }
        }
        println!("]");
    }
}
