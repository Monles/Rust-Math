//! Neural Network Framework
//!
//! A PyTorch/TensorFlow-like neural network framework built from scratch
//! Provides layers, activation functions, loss functions, and training loop

pub mod layers;
pub mod activations;
pub mod loss;
pub mod optimizers;
pub mod network;

pub use network::NeuralNetwork;
pub use layers::{Layer, Dense, ActivationLayer};
pub use activations::{Activation, ReLU, Sigmoid, Tanh};
pub use loss::{LossFunction, MSELoss, CrossEntropyLoss};
