//! Probability and Statistics Module
//!
//! Provides:
//! - Probability distributions (Normal, Bernoulli, Categorical, etc.)
//! - Bayesian inference
//! - Statistical methods
//! - Sampling techniques

pub mod distributions;
pub mod bayesian;
pub mod statistics;

pub use distributions::{Distribution, Normal, Bernoulli};
