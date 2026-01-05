//! Combinatorics functions

/// Computes factorial: n!
pub fn factorial(n: u64) -> u64 {
    match n {
        0 | 1 => 1,
        _ => n * factorial(n - 1),
    }
}

/// Computes binomial coefficient: C(n, k) = n! / (k! * (n-k)!)
pub fn binomial_coefficient(n: u64, k: u64) -> u64 {
    if k > n {
        return 0;
    }
    factorial(n) / (factorial(k) * factorial(n - k))
}

/// Computes permutations: P(n, k) = n! / (n-k)!
pub fn permutations(n: u64, k: u64) -> u64 {
    if k > n {
        return 0;
    }
    factorial(n) / factorial(n - k)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_factorial() {
        assert_eq!(factorial(0), 1);
        assert_eq!(factorial(5), 120);
    }

    #[test]
    fn test_binomial_coefficient() {
        assert_eq!(binomial_coefficient(5, 2), 10);
        assert_eq!(binomial_coefficient(10, 3), 120);
    }
}
