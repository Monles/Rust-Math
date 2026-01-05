# Getting Started with Rust Math AI

## Installation

### Prerequisites
- Rust 1.70 or later
- Cargo (comes with Rust)

### Clone and Build

```bash
git clone https://github.com/yourusername/Rust-Math.git
cd Rust-Math
cargo build
```

### Run Tests

```bash
cargo test
```

### Run Examples

```bash
# List all examples
cargo run --example

# Run specific example
cargo run --example vector_operations
cargo run --example matrix_operations
```

## Your First Program

Create a new file `my_first_nn.rs` in the `examples/` directory:

```rust
use rust_math_ai::linear_algebra::{Vector, Matrix};
use rust_math_ai::neural_network::{NeuralNetwork, Dense};

fn main() {
    // Create a simple neural network
    let mut nn = NeuralNetwork::new();

    // Add layers: 2 inputs -> 3 hidden -> 1 output
    nn.add_layer(Box::new(Dense::new(2, 3)));
    nn.add_layer(Box::new(Dense::new(3, 1)));

    // Create input
    let input = Vector::new(vec![1.0, 2.0]);

    // Forward pass
    let output = nn.forward(&input);

    println!("Input: {:?}", input);
    println!("Output: {:?}", output);
}
```

Run it:
```bash
cargo run --example my_first_nn
```

## Core Concepts

### 1. Vectors

Vectors represent 1D arrays of numbers:

```rust
use rust_math_ai::linear_algebra::Vector;

// Create a vector
let v1 = Vector::new(vec![1.0, 2.0, 3.0]);
let v2 = Vector::zeros(3);  // [0.0, 0.0, 0.0]
let v3 = Vector::ones(3);   // [1.0, 1.0, 1.0]

// Operations
let dot = v1.dot(&v2);      // Dot product
let norm = v1.norm();       // Length (L2 norm)
let v4 = v1 + v2;          // Addition
let v5 = v1 * 2.0;         // Scalar multiplication
```

### 2. Matrices

Matrices represent 2D arrays:

```rust
use rust_math_ai::linear_algebra::Matrix;

// Create a 2x3 matrix
let m = Matrix::new(2, 3, vec![
    1.0, 2.0, 3.0,
    4.0, 5.0, 6.0
]);

// Operations
let mt = m.transpose();              // Transpose
let identity = Matrix::identity(3);  // Identity matrix
let m2 = Matrix::zeros(2, 2);       // Zero matrix

// Matrix multiplication
let m1 = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
let m2 = Matrix::new(2, 2, vec![5.0, 6.0, 7.0, 8.0]);
let result = m1.matmul(&m2);
```

### 3. Neural Networks

Build networks layer by layer:

```rust
use rust_math_ai::neural_network::{NeuralNetwork, Dense};

let mut nn = NeuralNetwork::new();

// Add layers
nn.add_layer(Box::new(Dense::new(784, 128)));  // Input layer
nn.add_layer(Box::new(Dense::new(128, 64)));   // Hidden layer
nn.add_layer(Box::new(Dense::new(64, 10)));    // Output layer

// Forward pass
let input = Vector::new(vec![0.5; 784]);  // MNIST-sized input
let output = nn.forward(&input);          // Get predictions
```

### 4. Activation Functions

Apply non-linearity:

```rust
use rust_math_ai::neural_network::activations::{ReLU, Sigmoid, Tanh};

let relu = ReLU;
println!("ReLU(5.0) = {}", relu.forward(5.0));    // 5.0
println!("ReLU(-3.0) = {}", relu.forward(-3.0));  // 0.0

let sigmoid = Sigmoid;
println!("Sigmoid(0.0) = {}", sigmoid.forward(0.0)); // 0.5
```

### 5. Loss Functions

Measure prediction error:

```rust
use rust_math_ai::neural_network::loss::{MSELoss, CrossEntropyLoss};

let mse = MSELoss;
let predicted = Vector::new(vec![0.8, 0.2]);
let target = Vector::new(vec![1.0, 0.0]);
let loss = mse.compute(&predicted, &target);
println!("MSE Loss: {}", loss);
```

## Next Steps

1. **Explore Examples**: Check out `examples/` directory
2. **Read Theory**: See `docs/theory/` for mathematical background
3. **Try Tutorials**: Work through `docs/tutorials/`
4. **Build Something**: Create your own neural network
5. **Contribute**: See `docs/CONTRIBUTING.md`

## Common Patterns

### Training Loop (Skeleton)

```rust
// TODO: This is a template for future training implementation
for epoch in 0..num_epochs {
    for (input, target) in training_data {
        // Forward pass
        let output = network.forward(&input);

        // Compute loss
        let loss = loss_fn.compute(&output, &target);

        // Backward pass (TODO: not yet implemented)
        // network.backward(&loss_gradient);

        // Update weights (TODO: not yet implemented)
        // optimizer.step(&mut network.parameters());
    }
}
```

## Troubleshooting

### Build Errors
```bash
# Clean and rebuild
cargo clean
cargo build
```

### Test Failures
```bash
# Run specific test
cargo test test_name

# Run with output
cargo test -- --nocapture
```

### Documentation
```bash
# Build and open docs
cargo doc --open
```

## Resources

- [Rust Book](https://doc.rust-lang.org/book/)
- [Linear Algebra Review](./theory/linear_algebra.md)
- [Neural Networks Basics](./theory/neural_networks.md)
- [API Documentation](../target/doc/rust_math_ai/index.html)
