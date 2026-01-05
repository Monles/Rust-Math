//! Modern optimizers (SGD, Adam, RMSprop, etc.)

/// Trait for optimization algorithms
pub trait Optimizer {
    /// Update parameters given gradients
    fn step(&mut self, params: &mut [f64], gradients: &[f64]);

    /// Reset optimizer state
    fn reset(&mut self);
}

/// Stochastic Gradient Descent with momentum
pub struct SGD {
    learning_rate: f64,
    momentum: f64,
    velocity: Vec<f64>,
}

impl SGD {
    /// Creates a new SGD optimizer
    pub fn new(learning_rate: f64, momentum: f64) -> Self {
        Self {
            learning_rate,
            momentum,
            velocity: Vec::new(),
        }
    }
}

impl Optimizer for SGD {
    fn step(&mut self, params: &mut [f64], gradients: &[f64]) {
        if self.velocity.is_empty() {
            self.velocity = vec![0.0; params.len()];
        }

        for i in 0..params.len() {
            self.velocity[i] = self.momentum * self.velocity[i] - self.learning_rate * gradients[i];
            params[i] += self.velocity[i];
        }
    }

    fn reset(&mut self) {
        self.velocity.clear();
    }
}

/// Adam optimizer (Adaptive Moment Estimation)
pub struct Adam {
    learning_rate: f64,
    beta1: f64,
    beta2: f64,
    epsilon: f64,
    t: usize,
    m: Vec<f64>, // First moment estimate
    v: Vec<f64>, // Second moment estimate
}

impl Adam {
    /// Creates a new Adam optimizer with default parameters
    pub fn new(learning_rate: f64) -> Self {
        Self {
            learning_rate,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            t: 0,
            m: Vec::new(),
            v: Vec::new(),
        }
    }
}

impl Optimizer for Adam {
    fn step(&mut self, params: &mut [f64], gradients: &[f64]) {
        if self.m.is_empty() {
            self.m = vec![0.0; params.len()];
            self.v = vec![0.0; params.len()];
        }

        self.t += 1;

        for i in 0..params.len() {
            // Update biased first moment estimate
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * gradients[i];

            // Update biased second moment estimate
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * gradients[i].powi(2);

            // Compute bias-corrected moment estimates
            let m_hat = self.m[i] / (1.0 - self.beta1.powi(self.t as i32));
            let v_hat = self.v[i] / (1.0 - self.beta2.powi(self.t as i32));

            // Update parameters
            params[i] -= self.learning_rate * m_hat / (v_hat.sqrt() + self.epsilon);
        }
    }

    fn reset(&mut self) {
        self.t = 0;
        self.m.clear();
        self.v.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sgd_optimizer() {
        let mut sgd = SGD::new(0.1, 0.9);
        let mut params = vec![1.0, 2.0];
        let gradients = vec![0.5, 0.5];

        sgd.step(&mut params, &gradients);
        assert_ne!(params[0], 1.0); // Should have changed
    }

    #[test]
    fn test_adam_optimizer() {
        let mut adam = Adam::new(0.001);
        let mut params = vec![1.0, 2.0];
        let gradients = vec![0.5, 0.5];

        adam.step(&mut params, &gradients);
        assert_ne!(params[0], 1.0); // Should have changed
    }
}
