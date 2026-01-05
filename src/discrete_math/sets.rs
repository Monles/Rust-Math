//! Set theory operations

use std::collections::HashSet;
use std::hash::Hash;

/// Computes union of two sets
pub fn union<T: Eq + Hash + Clone>(a: &HashSet<T>, b: &HashSet<T>) -> HashSet<T> {
    a.union(b).cloned().collect()
}

/// Computes intersection of two sets
pub fn intersection<T: Eq + Hash + Clone>(a: &HashSet<T>, b: &HashSet<T>) -> HashSet<T> {
    a.intersection(b).cloned().collect()
}

/// Computes difference of two sets (A - B)
pub fn difference<T: Eq + Hash + Clone>(a: &HashSet<T>, b: &HashSet<T>) -> HashSet<T> {
    a.difference(b).cloned().collect()
}

/// Computes symmetric difference (elements in A or B but not both)
pub fn symmetric_difference<T: Eq + Hash + Clone>(a: &HashSet<T>, b: &HashSet<T>) -> HashSet<T> {
    a.symmetric_difference(b).cloned().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_set_operations() {
        let a: HashSet<i32> = vec![1, 2, 3].into_iter().collect();
        let b: HashSet<i32> = vec![3, 4, 5].into_iter().collect();

        let u = union(&a, &b);
        assert_eq!(u.len(), 5);

        let i = intersection(&a, &b);
        assert_eq!(i.len(), 1);
        assert!(i.contains(&3));
    }
}
