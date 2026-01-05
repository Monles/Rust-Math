//! Optimization Theory Module
//!
//! Provides:
//! - Gradient descent variants (SGD, momentum, Adam, RMSprop)
//! - Convex optimization
//! - Non-convex optimization
//! - Learning rate schedules

pub mod gradient_descent;
pub mod optimizers;
pub mod learning_rate;

pub use optimizers::{Optimizer, SGD, Adam};
