//! Example: Solving the XOR problem with a neural network
//!
//! XOR is a classic non-linearly separable problem that requires a hidden layer.
//!
//! Run with: cargo run --example xor_problem

use rust_math_ai::neural_network::{NeuralNetwork, Dense, ActivationLayer};
use rust_math_ai::neural_network::activations::{Tanh, Sigmoid};
use rust_math_ai::neural_network::loss::MSELoss;
use rust_math_ai::linear_algebra::Vector;

fn main() {
    println!("=== XOR Problem with Neural Network ===\n");

    // Create neural network with activation layers
    // Architecture: Input(2) -> Dense(8) -> Tanh -> Dense(1) -> Sigmoid
    let mut nn = NeuralNetwork::new();
    nn.add_layer(Box::new(Dense::new(2, 8)));
    nn.add_layer(Box::new(ActivationLayer::new(Box::new(Tanh))));
    nn.add_layer(Box::new(Dense::new(8, 1)));
    nn.add_layer(Box::new(ActivationLayer::new(Box::new(Sigmoid))));

    println!("Network architecture: 2 -> Dense(8) -> Tanh -> Dense(1) -> Sigmoid");

    // XOR training data
    let inputs = vec![
        Vector::new(vec![0.0, 0.0]), // XOR(0,0) = 0
        Vector::new(vec![0.0, 1.0]), // XOR(0,1) = 1
        Vector::new(vec![1.0, 0.0]), // XOR(1,0) = 1
        Vector::new(vec![1.0, 1.0]), // XOR(1,1) = 0
    ];

    let targets = vec![
        Vector::new(vec![0.0]),
        Vector::new(vec![1.0]),
        Vector::new(vec![1.0]),
        Vector::new(vec![0.0]),
    ];

    println!("\nXOR Truth Table:");
    println!("  Input  | Target");
    println!("  -------|-------");
    println!("  0  0   |   0");
    println!("  0  1   |   1");
    println!("  1  0   |   1");
    println!("  1  1   |   0");

    // Test forward pass before training
    println!("\nBefore training (random weights):");
    for (i, input) in inputs.iter().enumerate() {
        let output = nn.forward(input);
        println!("  Input: [{:.0}, {:.0}] -> Output: {:.4} (Target: {:.0})",
                 input[0], input[1], output[0], targets[i][0]);
    }

    // Train the network
    println!("\nTraining the network...");
    let loss_fn = MSELoss;
    let learning_rate = 0.5;
    let epochs = 10000;

    let losses = nn.train(&inputs, &targets, &loss_fn, learning_rate, epochs);

    println!("\nTraining complete!");
    println!("Final loss: {:.6}", losses.last().unwrap());

    // Test after training
    println!("\nAfter training:");
    let mut correct = 0;
    for (i, input) in inputs.iter().enumerate() {
        let output = nn.forward(input);
        let predicted = if output[0] > 0.5 { 1.0 } else { 0.0 };
        let is_correct = (predicted - targets[i][0]).abs() < 0.1;
        if is_correct {
            correct += 1;
        }

        println!("  Input: [{:.0}, {:.0}] -> Output: {:.4} -> Predicted: {:.0} (Target: {:.0}) {}",
                 input[0], input[1], output[0], predicted, targets[i][0],
                 if is_correct { "✓" } else { "✗" });
    }

    println!("\nAccuracy: {}/{} ({:.1}%)", correct, inputs.len(),
             (correct as f64 / inputs.len() as f64) * 100.0);

    // Print loss curve summary
    println!("\nLoss progression:");
    let checkpoints = [0, epochs / 4, epochs / 2, 3 * epochs / 4, epochs - 1];
    for &checkpoint in &checkpoints {
        println!("  Epoch {}: {:.6}", checkpoint, losses[checkpoint]);
    }
}
