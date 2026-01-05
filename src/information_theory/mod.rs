//! Information Theory Module
//!
//! Provides:
//! - Entropy and information measures
//! - KL divergence
//! - Mutual information
//! - Cross-entropy loss

pub mod entropy;
pub mod divergence;
pub mod mutual_info;

pub use entropy::{entropy, cross_entropy};
pub use divergence::kl_divergence;
