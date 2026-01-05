# Synthetic Datasets

This directory contains utilities for generating synthetic datasets for testing and demonstration.

## Available Generators

### 1. Linear Regression Data
```rust
// Generate data following y = mx + b + noise
let (x, y) = generate_linear_data(n_samples, slope, intercept, noise_level);
```

### 2. XOR Problem
```rust
// Classic non-linearly separable binary classification
let (inputs, labels) = generate_xor_data();
// Returns: ([0,0]→0, [0,1]→1, [1,0]→1, [1,1]→0)
```

### 3. Clustering Data
```rust
// Multi-cluster point clouds for k-means testing
let data = generate_cluster_data(n_clusters, points_per_cluster, separation);
```

### 4. Spiral Data
```rust
// Non-linearly separable spirals
let (points, labels) = generate_spiral_data(n_points, n_spirals);
```

## Usage

See example programs:

```bash
# Linear regression demonstration
cargo run --example linear_regression_demo

# XOR problem
cargo run --example xor_problem

# Clustering
cargo run --example kmeans_clustering
```

## Implementation

Data generation utilities are implemented in `examples/utils/data_generators.rs`.

## Characteristics

All synthetic datasets are designed to:
- Be reproducible (with fixed random seed)
- Scale easily (configurable size)
- Demonstrate specific mathematical concepts
- Test specific algorithm capabilities
