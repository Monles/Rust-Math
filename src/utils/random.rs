//! Random number generation utilities

use rand::Rng;

/// Generates a random vector with values in range [min, max]
pub fn random_vector(size: usize, min: f64, max: f64) -> Vec<f64> {
    let mut rng = rand::thread_rng();
    (0..size).map(|_| rng.gen_range(min..max)).collect()
}

/// Generates a random matrix with values in range [min, max]
pub fn random_matrix(rows: usize, cols: usize, min: f64, max: f64) -> Vec<f64> {
    random_vector(rows * cols, min, max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_random_vector() {
        let v = random_vector(10, 0.0, 1.0);
        assert_eq!(v.len(), 10);
        assert!(v.iter().all(|&x| x >= 0.0 && x <= 1.0));
    }
}
