//! Integration tests for linear algebra module

use rust_math_ai::linear_algebra::{Vector, Matrix};

#[test]
fn test_vector_operations_integration() {
    let v1 = Vector::new(vec![1.0, 2.0, 3.0]);
    let v2 = Vector::new(vec![4.0, 5.0, 6.0]);

    // Test dot product
    let dot = v1.dot(&v2);
    assert_eq!(dot, 32.0);

    // Test addition
    let v3 = v1.clone() + v2.clone();
    assert_eq!(v3[0], 5.0);
    assert_eq!(v3[1], 7.0);
    assert_eq!(v3[2], 9.0);

    // Test norm
    let v = Vector::new(vec![3.0, 4.0]);
    assert_eq!(v.norm(), 5.0);
}

#[test]
fn test_matrix_operations_integration() {
    let m1 = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
    let m2 = Matrix::new(2, 2, vec![5.0, 6.0, 7.0, 8.0]);

    // Test matrix multiplication
    let result = m1.matmul(&m2);
    assert_eq!(result.get(0, 0), 19.0);
    assert_eq!(result.get(0, 1), 22.0);
    assert_eq!(result.get(1, 0), 43.0);
    assert_eq!(result.get(1, 1), 50.0);

    // Test transpose
    let m = Matrix::new(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let mt = m.transpose();
    assert_eq!(mt.rows(), 3);
    assert_eq!(mt.cols(), 2);
    assert_eq!(mt.get(0, 0), 1.0);
    assert_eq!(mt.get(2, 1), 6.0);
}

#[test]
fn test_matrix_vector_multiplication() {
    let m = Matrix::new(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let v = Vector::new(vec![1.0, 2.0, 3.0]);

    let result = m.mul_vec(&v);
    assert_eq!(result.len(), 2);
    assert_eq!(result[0], 14.0); // 1*1 + 2*2 + 3*3
    assert_eq!(result[1], 32.0); // 4*1 + 5*2 + 6*3
}
