//! Automatic Differentiation
//!
//! Implements computational graph-based automatic differentiation
//! This is the foundation for backpropagation in neural networks

use std::rc::Rc;
use std::cell::RefCell;

/// A variable in the computational graph that tracks gradients
#[derive(Clone)]
pub struct Variable {
    /// The current value
    pub value: f64,
    /// The gradient with respect to this variable
    pub grad: RefCell<f64>,
    /// Operation that created this variable (for backprop)
    _op: Option<Rc<dyn Fn()>>,
}

impl std::fmt::Debug for Variable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Variable")
            .field("value", &self.value)
            .field("grad", &self.grad)
            .finish()
    }
}

impl Variable {
    /// Creates a new variable with given value
    pub fn new(value: f64) -> Self {
        Self {
            value,
            grad: RefCell::new(0.0),
            _op: None,
        }
    }

    /// Resets the gradient to zero
    pub fn zero_grad(&self) {
        *self.grad.borrow_mut() = 0.0;
    }

    /// Gets the current gradient value
    pub fn get_grad(&self) -> f64 {
        *self.grad.borrow()
    }

    // TODO: Implement operations:
    // - Addition, subtraction, multiplication, division
    // - Power, exp, log
    // - Trigonometric functions
    // - Backward pass (chain rule application)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_variable_creation() {
        let v = Variable::new(5.0);
        assert_eq!(v.value, 5.0);
        assert_eq!(v.get_grad(), 0.0);
    }
}
