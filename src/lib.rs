//! Rust Math AI - A Mathematical Foundation Library for AI
//!
//! This library implements fundamental mathematical concepts for artificial intelligence
//! from scratch, focusing on educational clarity. It covers seven core areas:
//!
//! 1. **Linear Algebra** - Vectors, matrices, tensors, eigendecomposition, SVD
//! 2. **Calculus** - Gradient computation, automatic differentiation, backpropagation
//! 3. **Probability & Statistics** - Bayesian inference, distributions, statistical methods
//! 4. **Discrete Mathematics** - Graph theory, combinatorics, set theory, Boolean logic
//! 5. **Information Theory** - Entropy, KL divergence, mutual information, cross-entropy
//! 6. **Topology & Geometry** - Manifold learning, topological data analysis
//! 7. **Optimization Theory** - Gradient descent variants, convex/non-convex optimization
//!
//! # Example
//!
//! ```
//! use rust_math_ai::linear_algebra::Matrix;
//!
//! // Create a 2x2 matrix
//! let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
//! ```

#![warn(missing_docs)]
#![warn(clippy::all)]

// Core mathematical modules
pub mod linear_algebra;
pub mod calculus;
pub mod probability;
pub mod discrete_math;
pub mod information_theory;
pub mod topology;
pub mod optimization;

// Neural network framework
pub mod neural_network;

// Utilities and common types
pub mod utils;

// Re-export commonly used types
pub use linear_algebra::{Vector, Matrix};
pub use neural_network::NeuralNetwork;
