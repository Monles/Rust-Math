//! Geometric operations and transformations

/// Computes Euclidean distance between two points
pub fn euclidean_distance(p1: &[f64], p2: &[f64]) -> f64 {
    assert_eq!(p1.len(), p2.len(), "Points must have same dimension");
    p1.iter()
        .zip(p2.iter())
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// Computes Manhattan (L1) distance
pub fn manhattan_distance(p1: &[f64], p2: &[f64]) -> f64 {
    assert_eq!(p1.len(), p2.len(), "Points must have same dimension");
    p1.iter()
        .zip(p2.iter())
        .map(|(a, b)| (a - b).abs())
        .sum()
}

/// Computes cosine similarity between two vectors
pub fn cosine_similarity(v1: &[f64], v2: &[f64]) -> f64 {
    assert_eq!(v1.len(), v2.len(), "Vectors must have same dimension");

    let dot_product: f64 = v1.iter().zip(v2.iter()).map(|(a, b)| a * b).sum();
    let norm1: f64 = v1.iter().map(|x| x * x).sum::<f64>().sqrt();
    let norm2: f64 = v2.iter().map(|x| x * x).sum::<f64>().sqrt();

    dot_product / (norm1 * norm2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_euclidean_distance() {
        let p1 = vec![0.0, 0.0];
        let p2 = vec![3.0, 4.0];
        let dist = euclidean_distance(&p1, &p2);
        assert!((dist - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_cosine_similarity() {
        let v1 = vec![1.0, 0.0];
        let v2 = vec![1.0, 0.0];
        let sim = cosine_similarity(&v1, &v2);
        assert!((sim - 1.0).abs() < 1e-10);
    }
}
