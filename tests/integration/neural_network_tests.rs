//! Integration tests for neural network module

use rust_math_ai::neural_network::{NeuralNetwork, Dense};
use rust_math_ai::linear_algebra::Vector;

#[test]
fn test_neural_network_forward_pass() {
    let mut nn = NeuralNetwork::new();
    nn.add_layer(Box::new(Dense::new(3, 5)));
    nn.add_layer(Box::new(Dense::new(5, 2)));

    let input = Vector::new(vec![1.0, 2.0, 3.0]);
    let output = nn.forward(&input);

    assert_eq!(output.len(), 2);
}

#[test]
fn test_dense_layer_dimensions() {
    let mut layer = Dense::new(10, 5);
    let input = Vector::new(vec![1.0; 10]);
    let output = layer.forward(&input);

    assert_eq!(output.len(), 5);
}
