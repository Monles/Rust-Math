//! Probability distributions

use rand_distr::{Distribution as RandDistribution, Normal as RandNormal, Bernoulli as RandBernoulli};

/// Trait for probability distributions
pub trait Distribution {
    /// Sample from the distribution
    fn sample(&self) -> f64;

    /// Compute probability density/mass function
    fn pdf(&self, x: f64) -> f64;

    /// Compute mean
    fn mean(&self) -> f64;

    /// Compute variance
    fn variance(&self) -> f64;
}

/// Normal (Gaussian) distribution
pub struct Normal {
    mean: f64,
    std_dev: f64,
}

impl Normal {
    /// Creates a new normal distribution
    pub fn new(mean: f64, std_dev: f64) -> Self {
        assert!(std_dev > 0.0, "Standard deviation must be positive");
        Self { mean, std_dev }
    }
}

impl Distribution for Normal {
    fn sample(&self) -> f64 {
        let mut rng = rand::thread_rng();
        let normal = RandNormal::new(self.mean, self.std_dev).unwrap();
        normal.sample(&mut rng)
    }

    fn pdf(&self, x: f64) -> f64 {
        let variance = self.std_dev * self.std_dev;
        let coefficient = 1.0 / (self.std_dev * (2.0 * std::f64::consts::PI).sqrt());
        let exponent = -((x - self.mean).powi(2)) / (2.0 * variance);
        coefficient * exponent.exp()
    }

    fn mean(&self) -> f64 {
        self.mean
    }

    fn variance(&self) -> f64 {
        self.std_dev * self.std_dev
    }
}

/// Bernoulli distribution (coin flip)
pub struct Bernoulli {
    p: f64,
}

impl Bernoulli {
    /// Creates a new Bernoulli distribution with success probability p
    pub fn new(p: f64) -> Self {
        assert!((0.0..=1.0).contains(&p), "Probability must be in [0, 1]");
        Self { p }
    }
}

impl Distribution for Bernoulli {
    fn sample(&self) -> f64 {
        let mut rng = rand::thread_rng();
        let bernoulli = RandBernoulli::new(self.p).unwrap();
        if bernoulli.sample(&mut rng) { 1.0 } else { 0.0 }
    }

    fn pdf(&self, x: f64) -> f64 {
        if x == 1.0 {
            self.p
        } else if x == 0.0 {
            1.0 - self.p
        } else {
            0.0
        }
    }

    fn mean(&self) -> f64 {
        self.p
    }

    fn variance(&self) -> f64 {
        self.p * (1.0 - self.p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normal_distribution() {
        let normal = Normal::new(0.0, 1.0);
        assert_eq!(normal.mean(), 0.0);
        assert_eq!(normal.variance(), 1.0);

        // PDF at mean should be maximum
        let pdf_at_mean = normal.pdf(0.0);
        assert!(pdf_at_mean > 0.0);
    }

    #[test]
    fn test_bernoulli_distribution() {
        let bernoulli = Bernoulli::new(0.7);
        assert_eq!(bernoulli.mean(), 0.7);
        assert!((bernoulli.variance() - 0.21).abs() < 1e-10);
    }
}
