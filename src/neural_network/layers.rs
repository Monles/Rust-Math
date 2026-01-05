//! Neural network layers

use crate::linear_algebra::{Matrix, Vector};
use super::activations::Activation;
use rand::Rng;

/// Trait for neural network layers
pub trait Layer {
    /// Forward pass
    fn forward(&mut self, input: &Vector) -> Vector;

    /// Backward pass (returns gradient with respect to input)
    fn backward(&mut self, grad_output: &Vector) -> Vector;

    /// Get layer parameters (weights and biases)
    fn parameters(&self) -> Vec<&Matrix>;

    /// Get mutable parameters for updates
    fn parameters_mut(&mut self) -> Vec<&mut Matrix>;

    /// Downcast support for layer-specific operations
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any;
}

/// Fully connected (Dense) layer
pub struct Dense {
    weights: Matrix,
    biases: Vector,
    last_input: Option<Vector>,
    weight_gradients: Option<Matrix>,
    bias_gradients: Option<Vector>,
    input_size: usize,
    output_size: usize,
}

impl Dense {
    /// Creates a new dense layer with random initialization
    pub fn new(input_size: usize, output_size: usize) -> Self {
        let mut rng = rand::thread_rng();

        // Xavier/Glorot initialization
        let scale = (2.0 / (input_size + output_size) as f64).sqrt();

        let weights_data: Vec<f64> = (0..input_size * output_size)
            .map(|_| rng.gen_range(-scale..scale))
            .collect();

        let biases_data: Vec<f64> = (0..output_size).map(|_| 0.0).collect();

        Self {
            weights: Matrix::new(output_size, input_size, weights_data),
            biases: Vector::new(biases_data),
            last_input: None,
            weight_gradients: None,
            bias_gradients: None,
            input_size,
            output_size,
        }
    }

    /// Get weights
    pub fn weights(&self) -> &Matrix {
        &self.weights
    }

    /// Get biases
    pub fn biases(&self) -> &Vector {
        &self.biases
    }

    /// Get weight gradients
    pub fn weight_gradients(&self) -> Option<&Matrix> {
        self.weight_gradients.as_ref()
    }

    /// Get bias gradients
    pub fn bias_gradients(&self) -> Option<&Vector> {
        self.bias_gradients.as_ref()
    }

    /// Update weights with gradients
    pub fn update_weights(&mut self, learning_rate: f64) {
        if let (Some(weight_grads), Some(bias_grads)) = (&self.weight_gradients, &self.bias_gradients) {
            // Update weights: w = w - lr * grad_w
            for i in 0..self.weights.rows() {
                for j in 0..self.weights.cols() {
                    let idx = i * self.weights.cols() + j;
                    self.weights.data_mut()[idx] -= learning_rate * weight_grads.data()[idx];
                }
            }

            // Update biases: b = b - lr * grad_b
            for i in 0..self.output_size {
                self.biases.data_mut()[i] -= learning_rate * bias_grads[i];
            }
        }
    }
}

impl Layer for Dense {
    fn forward(&mut self, input: &Vector) -> Vector {
        assert_eq!(
            input.len(),
            self.input_size,
            "Input size mismatch"
        );

        self.last_input = Some(input.clone());

        // output = weights * input + bias
        let output = self.weights.mul_vec(input);

        // Add bias
        Vector::new(
            (0..self.output_size)
                .map(|i| output[i] + self.biases[i])
                .collect()
        )
    }

    fn backward(&mut self, grad_output: &Vector) -> Vector {
        // grad_output is dL/doutput (gradient of loss with respect to layer output)
        // We need to compute:
        // 1. dL/dinput (gradient with respect to input) - this is what we return
        // 2. dL/dW (gradient with respect to weights) - stored for parameter update
        // 3. dL/db (gradient with respect to biases) - stored for parameter update

        assert_eq!(grad_output.len(), self.output_size, "Gradient output size mismatch");

        let input = self.last_input.as_ref()
            .expect("Must call forward() before backward()");

        // Gradient with respect to weights: dL/dW = grad_output * input^T
        // For each weight W[i,j]: dL/dW[i,j] = grad_output[i] * input[j]
        let mut weight_grads_data = vec![0.0; self.output_size * self.input_size];
        for i in 0..self.output_size {
            for j in 0..self.input_size {
                weight_grads_data[i * self.input_size + j] = grad_output[i] * input[j];
            }
        }
        self.weight_gradients = Some(Matrix::new(self.output_size, self.input_size, weight_grads_data));

        // Gradient with respect to biases: dL/db = grad_output
        // (because output = W*x + b, so doutput/db = 1)
        self.bias_gradients = Some(grad_output.clone());

        // Gradient with respect to input: dL/dinput = W^T * grad_output
        let weights_t = self.weights.transpose();
        weights_t.mul_vec(grad_output)
    }

    fn parameters(&self) -> Vec<&Matrix> {
        vec![&self.weights]
    }

    fn parameters_mut(&mut self) -> Vec<&mut Matrix> {
        vec![&mut self.weights]
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// Activation layer wrapper
pub struct ActivationLayer {
    activation: Box<dyn Activation>,
    last_input: Option<Vector>,
}

impl ActivationLayer {
    /// Creates a new activation layer
    pub fn new(activation: Box<dyn Activation>) -> Self {
        Self {
            activation,
            last_input: None,
        }
    }
}

impl Layer for ActivationLayer {
    fn forward(&mut self, input: &Vector) -> Vector {
        self.last_input = Some(input.clone());
        Vector::new(
            input.data().iter()
                .map(|&x| self.activation.forward(x))
                .collect()
        )
    }

    fn backward(&mut self, grad_output: &Vector) -> Vector {
        let input = self.last_input.as_ref()
            .expect("Must call forward() before backward()");

        // For element-wise activation: dL/dinput[i] = dL/doutput[i] * activation'(input[i])
        Vector::new(
            input.data().iter().enumerate()
                .map(|(i, &x)| grad_output[i] * self.activation.derivative(x))
                .collect()
        )
    }

    fn parameters(&self) -> Vec<&Matrix> {
        vec![] // Activation layers have no parameters
    }

    fn parameters_mut(&mut self) -> Vec<&mut Matrix> {
        vec![] // Activation layers have no parameters
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dense_layer() {
        let mut layer = Dense::new(3, 2);
        let input = Vector::new(vec![1.0, 2.0, 3.0]);
        let output = layer.forward(&input);
        assert_eq!(output.len(), 2);
    }
}
