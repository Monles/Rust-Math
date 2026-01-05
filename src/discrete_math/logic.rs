//! Boolean logic operations

/// Logical AND
pub fn and(a: bool, b: bool) -> bool {
    a && b
}

/// Logical OR
pub fn or(a: bool, b: bool) -> bool {
    a || b
}

/// Logical NOT
pub fn not(a: bool) -> bool {
    !a
}

/// Logical XOR (exclusive OR)
pub fn xor(a: bool, b: bool) -> bool {
    a != b
}

/// Logical NAND
pub fn nand(a: bool, b: bool) -> bool {
    !(a && b)
}

/// Logical implication: A → B is equivalent to ¬A ∨ B
pub fn implies(a: bool, b: bool) -> bool {
    !a || b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_logic_operations() {
        assert_eq!(and(true, true), true);
        assert_eq!(or(false, true), true);
        assert_eq!(xor(true, true), false);
        assert_eq!(implies(true, false), false);
        assert_eq!(implies(false, false), true);
    }
}
