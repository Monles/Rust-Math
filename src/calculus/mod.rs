//! Calculus Module
//!
//! This module provides:
//! - Gradient computation
//! - Automatic differentiation (forward and reverse mode)
//! - Backpropagation for neural networks
//! - Numerical differentiation

pub mod autodiff;
pub mod gradient;
pub mod backprop;

pub use autodiff::Variable;
pub use gradient::compute_gradient;
