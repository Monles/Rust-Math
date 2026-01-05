//! Learning rate schedules

/// Trait for learning rate schedules
pub trait LearningRateSchedule {
    /// Get learning rate for given step
    fn get_lr(&self, step: usize) -> f64;
}

/// Constant learning rate
pub struct ConstantLR {
    lr: f64,
}

impl ConstantLR {
    /// Creates a constant learning rate schedule
    pub fn new(lr: f64) -> Self {
        Self { lr }
    }
}

impl LearningRateSchedule for ConstantLR {
    fn get_lr(&self, _step: usize) -> f64 {
        self.lr
    }
}

/// Exponential decay: lr = initial_lr * decay_rate^(step / decay_steps)
pub struct ExponentialDecay {
    initial_lr: f64,
    decay_rate: f64,
    decay_steps: usize,
}

impl ExponentialDecay {
    /// Creates exponential decay schedule
    pub fn new(initial_lr: f64, decay_rate: f64, decay_steps: usize) -> Self {
        Self {
            initial_lr,
            decay_rate,
            decay_steps,
        }
    }
}

impl LearningRateSchedule for ExponentialDecay {
    fn get_lr(&self, step: usize) -> f64 {
        self.initial_lr * self.decay_rate.powf((step / self.decay_steps) as f64)
    }
}

/// Step decay: reduce learning rate by factor at specific steps
pub struct StepDecay {
    initial_lr: f64,
    drop_factor: f64,
    drop_every: usize,
}

impl StepDecay {
    /// Creates step decay schedule
    pub fn new(initial_lr: f64, drop_factor: f64, drop_every: usize) -> Self {
        Self {
            initial_lr,
            drop_factor,
            drop_every,
        }
    }
}

impl LearningRateSchedule for StepDecay {
    fn get_lr(&self, step: usize) -> f64 {
        self.initial_lr * self.drop_factor.powi((step / self.drop_every) as i32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_constant_lr() {
        let schedule = ConstantLR::new(0.01);
        assert_eq!(schedule.get_lr(0), 0.01);
        assert_eq!(schedule.get_lr(100), 0.01);
    }

    #[test]
    fn test_exponential_decay() {
        let schedule = ExponentialDecay::new(1.0, 0.96, 100);
        let lr0 = schedule.get_lr(0);
        let lr100 = schedule.get_lr(100);
        assert!(lr100 < lr0); // Should decay
    }
}
