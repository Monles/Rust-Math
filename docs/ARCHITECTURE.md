# Project Architecture

## Overview

This project implements a neural network framework from scratch in Rust, covering the mathematical foundations of AI across seven core areas.

## Module Structure

```
rust-math-ai/
├── src/
│   ├── linear_algebra/      # Vector, Matrix, Tensor operations
│   ├── calculus/             # Autodiff, gradients, backprop
│   ├── probability/          # Distributions, Bayesian inference
│   ├── discrete_math/        # Graphs, combinatorics, logic
│   ├── information_theory/   # Entropy, KL divergence
│   ├── topology/             # Manifolds, TDA, geometry
│   ├── optimization/         # Gradient descent, optimizers
│   ├── neural_network/       # Layers, activations, loss
│   └── utils/                # Errors, metrics, helpers
├── tests/                    # Integration tests
├── benches/                  # Performance benchmarks
├── examples/                 # Demo programs
├── datasets/                 # Example data
└── docs/                     # Documentation
```

## Layer Dependencies

```
neural_network
    ├─> linear_algebra (Matrix/Vector ops)
    ├─> calculus (Backpropagation)
    ├─> optimization (Training algorithms)
    └─> information_theory (Loss functions)

optimization
    └─> calculus (Gradient computation)

topology
    └─> linear_algebra (Manifold operations)

probability
    └─> information_theory (Distributions)
```

## Design Principles

### 1. Educational Clarity
- Clear, readable code over micro-optimizations
- Extensive documentation and comments
- Step-by-step implementation of algorithms
- Mathematical formulas in doc comments

### 2. Built from Scratch
- Core algorithms implemented manually
- Minimal dependencies (only utilities)
- Understanding over performance (initially)
- Compare with existing libraries later

### 3. Modular Architecture
- Each math area is self-contained
- Clean interfaces between modules
- Reusable components
- Easy to test and benchmark

### 4. Type Safety
- Strong typing for dimensions
- Compile-time checks where possible
- Clear error messages
- Result types for fallible operations

## Key Components

### Linear Algebra Core
The foundation for all operations:
- `Vector`: 1D arrays with operations
- `Matrix`: 2D arrays with multiplication, transpose
- `Tensor`: N-dimensional arrays (future)

### Neural Network Framework
PyTorch-like API:
- `Layer` trait for composable layers
- `Dense` (fully connected) layers
- `Activation` functions (ReLU, Sigmoid, Tanh)
- `LossFunction` trait
- `Optimizer` trait (SGD, Adam)

### Automatic Differentiation
Computational graph for backprop:
- `Variable` with gradient tracking
- Forward pass computation
- Backward pass (chain rule)
- Gradient accumulation

## Future Architecture Plans

### Phase 2: Performance
- SIMD vectorization
- Parallel operations (rayon)
- GPU acceleration (CUDA/OpenCL)
- Memory pooling

### Phase 3: Advanced Features
- Convolutional layers
- Recurrent networks (LSTM, GRU)
- Attention mechanisms
- Model serialization

### Phase 4: Production
- Python bindings (PyO3)
- WASM compilation
- Distributed training
- Model deployment tools

## File Organization

### Source Code (`src/`)
Each module follows this pattern:
- `mod.rs`: Module interface and exports
- Implementation files: Core logic
- Tests: Unit tests in same file

### Examples (`examples/`)
- `basic/`: Simple demonstrations
- `neural_networks/`: Complete training examples
- `visualization/`: (Future) Interactive demos

### Tests (`tests/`)
- `integration/`: Cross-module tests
- Property-based tests for math operations

### Benchmarks (`benches/`)
- Performance tracking
- Comparison with existing libraries
- Optimization validation

## Build System

### Cargo Features (Future)
```toml
[features]
default = ["std"]
std = []
simd = []
cuda = ["cuda-sys"]
python = ["pyo3"]
```

### Profiles
- `dev`: Fast compilation, debug info
- `release`: Full optimization
- `bench`: Benchmarking configuration

## Testing Strategy

1. **Unit Tests**: Each function tested individually
2. **Integration Tests**: Cross-module functionality
3. **Property Tests**: Mathematical properties (e.g., A·B != B·A generally)
4. **Benchmark Tests**: Performance regression detection
5. **Example Tests**: Ensure examples compile and run

## Documentation Strategy

1. **API Docs**: `cargo doc` with examples
2. **Tutorials**: Step-by-step guides in `docs/tutorials/`
3. **Theory**: Mathematical background in `docs/theory/`
4. **Examples**: Runnable demonstrations
5. **README**: Quick start and overview
