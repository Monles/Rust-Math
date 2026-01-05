# Rust Math AI

A comprehensive mathematical foundation library for AI, built from scratch in Rust for educational purposes.

## Overview

This project implements the seven core mathematical pillars of artificial intelligence:

1. **Linear Algebra** - Vectors, matrices, tensors, eigendecomposition, SVD, matrix factorization
2. **Calculus** - Gradient computation, automatic differentiation, backpropagation
3. **Probability & Statistics** - Bayesian inference, probability distributions, statistical methods
4. **Discrete Mathematics** - Graph theory, combinatorics, set theory, Boolean logic
5. **Information Theory** - Entropy, KL divergence, mutual information, cross-entropy
6. **Topology & Geometry** - Manifold learning, topological data analysis, persistent homology
7. **Optimization Theory** - Gradient descent variants, convex/non-convex optimization

Additionally, it provides a **PyTorch-like neural network framework** built entirely from these mathematical foundations.

## Features

- **Educational Focus**: Clear, readable implementations prioritizing understanding over performance
- **Built from Scratch**: Core algorithms implemented manually with minimal dependencies
- **Comprehensive Coverage**: All fundamental math for modern AI systems
- **Well Tested**: Extensive unit tests, integration tests, and benchmarks
- **Rich Examples**: Demonstrations of every concept with real-world applications
- **Detailed Documentation**: Theory, tutorials, and API documentation

## Quick Start

### Installation

```bash
git clone https://github.com/yourusername/Rust-Math.git
cd Rust-Math
cargo build
```

### Run Examples

```bash
# Vector and matrix operations
cargo run --example vector_operations
cargo run --example matrix_operations

# Probability and statistics
cargo run --example probability_demo

# Information theory
cargo run --example information_theory_demo

# Neural networks
cargo run --example xor_problem
cargo run --example gradient_descent_demo
```

### Run Tests

```bash
cargo test
```

### Run Benchmarks

```bash
cargo bench
```

## Usage Example

```rust
use rust_math_ai::linear_algebra::{Vector, Matrix};
use rust_math_ai::neural_network::{NeuralNetwork, Dense};

fn main() {
    // Linear algebra
    let v1 = Vector::new(vec![1.0, 2.0, 3.0]);
    let v2 = Vector::new(vec![4.0, 5.0, 6.0]);
    let dot_product = v1.dot(&v2);  // 32.0

    // Matrix operations
    let m = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
    let mt = m.transpose();

    // Neural network
    let mut nn = NeuralNetwork::new();
    nn.add_layer(Box::new(Dense::new(3, 5)));
    nn.add_layer(Box::new(Dense::new(5, 2)));

    let input = Vector::new(vec![1.0, 2.0, 3.0]);
    let output = nn.forward(&input);

    println!("Output: {:?}", output);
}
```

## Project Structure

```
rust-math-ai/
├── src/
│   ├── linear_algebra/      # Vector, Matrix, Tensor operations
│   ├── calculus/             # Autodiff, gradients, backpropagation
│   ├── probability/          # Distributions, Bayesian inference
│   ├── discrete_math/        # Graphs, combinatorics, logic
│   ├── information_theory/   # Entropy, KL divergence
│   ├── topology/             # Manifolds, TDA, geometry
│   ├── optimization/         # Gradient descent, optimizers
│   ├── neural_network/       # Layers, activations, loss functions
│   └── utils/                # Error handling, metrics
├── tests/                    # Integration tests
├── benches/                  # Performance benchmarks
├── examples/                 # Demo programs
│   ├── basic/               # Simple demonstrations
│   └── neural_networks/     # Neural network examples
├── datasets/                 # Example datasets
│   ├── mnist/               # Handwritten digits
│   ├── iris/                # Iris flower classification
│   └── synthetic/           # Generated test data
└── docs/                     # Documentation
    ├── tutorials/           # Step-by-step guides
    ├── theory/              # Mathematical background
    └── api/                 # API documentation
```

## Learning Path

### Beginners
1. Start with [Getting Started Guide](docs/tutorials/01_getting_started.md)
2. Run basic examples: [vector_operations.rs](examples/basic/vector_operations.rs)
3. Understand linear algebra: [matrix_operations.rs](examples/basic/matrix_operations.rs)

### Intermediate
1. Explore probability: [probability_demo.rs](examples/basic/probability_demo.rs)
2. Learn optimization: [gradient_descent_demo.rs](examples/neural_networks/gradient_descent_demo.rs)
3. Build neural networks: [xor_problem.rs](examples/neural_networks/xor_problem.rs)

### Advanced
1. Study the theory documentation in [docs/theory/](docs/theory/)
2. Implement new algorithms (see [CONTRIBUTING.md](docs/CONTRIBUTING.md))
3. Benchmark and optimize performance

## Roadmap

### Phase 1: Educational Implementation (Current)
- [x] Core linear algebra operations
- [x] Basic neural network framework
- [x] Probability distributions
- [x] Information theory measures
- [ ] Complete automatic differentiation
- [ ] Full backpropagation implementation
- [ ] Training loop with optimizers

### Phase 2: Performance Optimization
- [ ] SIMD vectorization
- [ ] Parallel operations with Rayon
- [ ] Benchmark against NumPy/PyTorch
- [ ] Memory optimization

### Phase 3: Advanced Features
- [ ] Convolutional layers
- [ ] Recurrent networks (LSTM, GRU)
- [ ] Attention mechanisms
- [ ] Advanced optimizers (AdamW, LAMB)

### Phase 4: Production Ready
- [ ] GPU acceleration (CUDA/OpenCL)
- [ ] Model serialization
- [ ] Python bindings (PyO3)
- [ ] WASM compilation for web
- [ ] Distributed training

## Mathematical Background

This library implements concepts from:

- **Linear Algebra**: Foundation for all data transformations
- **Calculus**: Enables learning through gradient descent
- **Probability Theory**: Handles uncertainty and enables Bayesian reasoning
- **Information Theory**: Quantifies information and uncertainty
- **Discrete Math**: Graph algorithms, logical reasoning
- **Topology**: Understanding data manifolds and structure
- **Optimization**: Finding optimal parameters

For detailed mathematical explanations, see [Mathematical Foundations](docs/theory/mathematical_foundations.md).

## Why Rust?

- **Memory Safety**: No segfaults or memory leaks
- **Performance**: Zero-cost abstractions, as fast as C/C++
- **Concurrency**: Fearless concurrency without data races
- **Type System**: Strong typing catches errors at compile time
- **Ecosystem**: Great package manager (Cargo) and tooling

## Dependencies

Minimal dependencies for educational clarity:

- `num-traits` - Number trait abstractions
- `rand` - Random number generation
- `rand_distr` - Probability distributions
- `thiserror` - Error handling

Development dependencies:
- `criterion` - Benchmarking
- `approx` - Floating point comparisons
- `proptest` - Property-based testing

## Contributing

We welcome contributions! See [CONTRIBUTING.md](docs/CONTRIBUTING.md) for guidelines.

Areas where help is needed:
- Core algorithm implementations (eigendecomposition, SVD, full backprop)
- More examples and tutorials
- Performance optimizations
- Documentation improvements
- Testing and validation

## Documentation

- [Getting Started](docs/tutorials/01_getting_started.md) - First steps
- [Architecture](docs/ARCHITECTURE.md) - Project design
- [Contributing](docs/CONTRIBUTING.md) - How to contribute
- [API Docs](https://docs.rs/rust-math-ai) - Generated documentation

Build documentation locally:
```bash
cargo doc --open
```

## Testing

```bash
# Run all tests
cargo test

# Run specific test
cargo test test_vector_addition

# Run tests with output
cargo test -- --nocapture

# Run benchmarks
cargo bench
```

## Examples

### Linear Algebra
```bash
cargo run --example vector_operations
cargo run --example matrix_operations
```

### Probability & Statistics
```bash
cargo run --example probability_demo
```

### Information Theory
```bash
cargo run --example information_theory_demo
```

### Neural Networks
```bash
cargo run --example xor_problem
cargo run --example gradient_descent_demo
```

## License

Licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or http://www.apache.org/licenses/LICENSE-2.0)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or http://opensource.org/licenses/MIT)

at your option.

## Acknowledgments

This project is inspired by:
- The mathematical foundations paper provided in the initial prompt
- PyTorch and TensorFlow neural network APIs
- Educational resources from Stanford CS231n, MIT 18.06, and others
- The Rust ML ecosystem

## Citation

If you use this project for research or education, please cite:

```bibtex
@software{rust_math_ai,
  title = {Rust Math AI: Mathematical Foundations for AI},
  author = {Your Name},
  year = {2026},
  url = {https://github.com/yourusername/Rust-Math}
}
```

## Contact

- Issues: [GitHub Issues](https://github.com/yourusername/Rust-Math/issues)
- Discussions: [GitHub Discussions](https://github.com/yourusername/Rust-Math/discussions)

---

**Status**: 🚧 Educational project under active development. Not yet production-ready.

**Current Phase**: Phase 1 - Educational Implementation
