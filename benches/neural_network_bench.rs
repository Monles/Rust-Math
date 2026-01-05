//! Benchmarks for neural network operations

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use rust_math_ai::neural_network::{NeuralNetwork, Dense};
use rust_math_ai::linear_algebra::Vector;

fn neural_network_forward_benchmark(c: &mut Criterion) {
    let mut nn = NeuralNetwork::new();
    nn.add_layer(Box::new(Dense::new(784, 128)));
    nn.add_layer(Box::new(Dense::new(128, 64)));
    nn.add_layer(Box::new(Dense::new(64, 10)));

    let input = Vector::new(vec![0.5; 784]);

    c.bench_function("nn_forward_mnist_size", |b| {
        b.iter(|| {
            black_box(nn.forward(&input))
        })
    });
}

criterion_group!(benches, neural_network_forward_benchmark);
criterion_main!(benches);
