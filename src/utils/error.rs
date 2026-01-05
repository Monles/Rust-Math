//! Error types for the library

use thiserror::Error;

/// Main error type for the library
#[derive(Error, Debug)]
pub enum MathError {
    /// Dimension mismatch in linear algebra operations
    #[error("Dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },

    /// Invalid parameter value
    #[error("Invalid parameter: {0}")]
    InvalidParameter(String),

    /// Numerical computation error
    #[error("Numerical error: {0}")]
    NumericalError(String),

    /// Convergence failure
    #[error("Failed to converge after {iterations} iterations")]
    ConvergenceError { iterations: usize },

    /// Not yet implemented
    #[error("Not implemented: {0}")]
    NotImplemented(String),
}

/// Result type using MathError
pub type Result<T> = std::result::Result<T, MathError>;
