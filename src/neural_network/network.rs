//! Neural network implementation

use super::layers::{Layer, Dense};
use super::loss::LossFunction;
use crate::linear_algebra::Vector;

/// A sequential neural network
pub struct NeuralNetwork {
    layers: Vec<Box<dyn Layer>>,
}

impl NeuralNetwork {
    /// Creates a new empty neural network
    pub fn new() -> Self {
        Self {
            layers: Vec::new(),
        }
    }

    /// Adds a layer to the network
    pub fn add_layer(&mut self, layer: Box<dyn Layer>) {
        self.layers.push(layer);
    }

    /// Forward pass through the network
    pub fn forward(&mut self, input: &Vector) -> Vector {
        let mut output = input.clone();
        for layer in &mut self.layers {
            output = layer.forward(&output);
        }
        output
    }

    /// Backward pass (backpropagation)
    pub fn backward(&mut self, mut grad_output: Vector) {
        // Backpropagate through layers in reverse order
        for layer in self.layers.iter_mut().rev() {
            grad_output = layer.backward(&grad_output);
        }
    }

    /// Train the network on a single batch
    pub fn train_step(
        &mut self,
        inputs: &[Vector],
        targets: &[Vector],
        loss_fn: &dyn LossFunction,
        learning_rate: f64,
    ) -> f64 {
        assert_eq!(inputs.len(), targets.len(), "Inputs and targets must have same length");

        let mut total_loss = 0.0;

        // Train on each sample in the batch
        for (input, target) in inputs.iter().zip(targets.iter()) {
            // Forward pass
            let output = self.forward(input);

            // Compute loss
            let loss = loss_fn.compute(&output, target);
            total_loss += loss;

            // Compute gradient of loss with respect to output
            let grad_output = loss_fn.gradient(&output, target);

            // Backward pass
            self.backward(grad_output);

            // Update weights in Dense layers
            self.update_weights(learning_rate);
        }

        total_loss / inputs.len() as f64
    }

    /// Update weights using stored gradients
    fn update_weights(&mut self, learning_rate: f64) {
        for layer in &mut self.layers {
            // Try to downcast to Dense layer
            if let Some(dense) = layer.as_any_mut().downcast_mut::<Dense>() {
                dense.update_weights(learning_rate);
            }
        }
    }

    /// Train the network for multiple epochs
    pub fn train(
        &mut self,
        inputs: &[Vector],
        targets: &[Vector],
        loss_fn: &dyn LossFunction,
        learning_rate: f64,
        epochs: usize,
    ) -> Vec<f64> {
        let mut losses = Vec::new();

        for epoch in 0..epochs {
            let loss = self.train_step(inputs, targets, loss_fn, learning_rate);
            losses.push(loss);

            if epoch % (epochs / 10).max(1) == 0 {
                println!("Epoch {}: Loss = {:.6}", epoch, loss);
            }
        }

        losses
    }
}

impl Default for NeuralNetwork {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::layers::Dense;

    #[test]
    fn test_network_creation() {
        let mut nn = NeuralNetwork::new();
        nn.add_layer(Box::new(Dense::new(3, 5)));
        nn.add_layer(Box::new(Dense::new(5, 2)));

        let input = Vector::new(vec![1.0, 2.0, 3.0]);
        let output = nn.forward(&input);
        assert_eq!(output.len(), 2);
    }
}
