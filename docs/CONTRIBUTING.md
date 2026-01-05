# Contributing Guide

Thank you for your interest in contributing to Rust Math AI!

## Getting Started

1. **Fork the repository**
2. **Clone your fork**:
   ```bash
   git clone https://github.com/yourusername/Rust-Math.git
   cd Rust-Math
   ```

3. **Build the project**:
   ```bash
   cargo build
   ```

4. **Run tests**:
   ```bash
   cargo test
   ```

## Development Workflow

### 1. Pick an Issue or Feature

Look for issues tagged with:
- `good-first-issue`: Great for newcomers
- `help-wanted`: Community contributions welcome
- `enhancement`: New features
- `bug`: Bug fixes

### 2. Create a Branch

```bash
git checkout -b feature/your-feature-name
```

Use prefixes:
- `feature/`: New functionality
- `fix/`: Bug fixes
- `docs/`: Documentation
- `perf/`: Performance improvements

### 3. Make Changes

Follow these guidelines:

#### Code Style
- Use `rustfmt`: `cargo fmt`
- Use `clippy`: `cargo clippy`
- Follow Rust naming conventions
- Add doc comments for public APIs

#### Testing
- Add unit tests for new functions
- Add integration tests for features
- Ensure all tests pass: `cargo test`
- Add benchmarks for performance-critical code

#### Documentation
- Update doc comments
- Add examples to doc comments
- Update relevant README files
- Add theory/math background if applicable

### 4. Commit Changes

Write clear commit messages:
```
Add matrix eigendecomposition using QR algorithm

- Implement iterative QR decomposition
- Add convergence criteria
- Include tests for symmetric matrices
- Document algorithm complexity
```

### 5. Push and Create PR

```bash
git push origin feature/your-feature-name
```

Create a Pull Request with:
- Clear title
- Description of changes
- Related issue numbers
- Testing performed

## Contribution Areas

### Priority Areas

1. **Core Math Implementations**
   - Eigendecomposition
   - SVD
   - Full backpropagation
   - Convolution operations

2. **Neural Network Features**
   - Training loop implementation
   - More layer types
   - Regularization techniques
   - Model serialization

3. **Testing & Validation**
   - More comprehensive tests
   - Property-based tests
   - Benchmark suite
   - Comparison with NumPy/PyTorch

4. **Documentation**
   - Tutorial examples
   - Mathematical theory docs
   - API documentation
   - Video tutorials

5. **Performance**
   - SIMD vectorization
   - Parallel operations
   - GPU acceleration
   - Memory optimization

### Code Guidelines

#### Educational Clarity First
```rust
// GOOD: Clear and educational
pub fn matrix_multiply(a: &Matrix, b: &Matrix) -> Matrix {
    // Standard matrix multiplication: C[i,j] = Σ A[i,k] * B[k,j]
    let mut result = Matrix::zeros(a.rows, b.cols);
    for i in 0..a.rows {
        for j in 0..b.cols {
            for k in 0..a.cols {
                result[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    result
}

// AVOID: Clever but unclear
pub fn matrix_multiply(a: &Matrix, b: &Matrix) -> Matrix {
    a.rows().flat_map(|r| b.cols().map(|c| r.dot(c))).collect()
}
```

#### Document the Math
```rust
/// Computes the sigmoid activation function
///
/// # Formula
/// σ(x) = 1 / (1 + e^(-x))
///
/// # Properties
/// - Output range: (0, 1)
/// - Derivative: σ'(x) = σ(x)(1 - σ(x))
/// - Used for binary classification
///
/// # Example
/// ```
/// let sigmoid = Sigmoid::new();
/// assert_eq!(sigmoid.forward(0.0), 0.5);
/// ```
pub fn forward(&self, x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}
```

#### Error Handling
```rust
// Use Result for operations that can fail
pub fn inverse(&self) -> Result<Matrix, MathError> {
    if !self.is_square() {
        return Err(MathError::InvalidOperation(
            "Cannot invert non-square matrix".into()
        ));
    }
    // ... implementation
}
```

## Testing Guidelines

### Unit Tests
```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vector_addition() {
        let v1 = Vector::new(vec![1.0, 2.0]);
        let v2 = Vector::new(vec![3.0, 4.0]);
        let result = v1 + v2;
        assert_eq!(result[0], 4.0);
        assert_eq!(result[1], 6.0);
    }
}
```

### Integration Tests
```rust
// tests/integration/linear_algebra_tests.rs
use rust_math_ai::linear_algebra::{Vector, Matrix};

#[test]
fn test_matrix_vector_workflow() {
    let m = Matrix::identity(3);
    let v = Vector::ones(3);
    let result = m.mul_vec(&v);
    assert_eq!(result, v);
}
```

### Benchmarks
```rust
use criterion::{black_box, criterion_group, criterion_main, Criterion};

fn matrix_mul_benchmark(c: &mut Criterion) {
    let m = Matrix::random(100, 100);
    c.bench_function("matrix_mul_100", |b| {
        b.iter(|| black_box(m.matmul(&m)))
    });
}
```

## Questions?

- Open an issue for discussion
- Join our Discord (if available)
- Read existing code for patterns
- Look at similar implementations

## License

By contributing, you agree that your contributions will be licensed under the same license as the project (MIT OR Apache-2.0).
