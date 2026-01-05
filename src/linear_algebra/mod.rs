//! Linear Algebra Module
//!
//! This module provides fundamental linear algebra operations including:
//! - Vectors and vector operations
//! - Matrices and matrix operations
//! - Tensors for multi-dimensional arrays
//! - Eigendecomposition
//! - Singular Value Decomposition (SVD)
//! - Matrix factorization techniques

pub mod vector;
pub mod matrix;
pub mod tensor;
pub mod decomposition;
pub mod factorization;

pub use vector::Vector;
pub use matrix::Matrix;
pub use tensor::Tensor;
