//! Tensor implementation for multi-dimensional arrays
//!
//! Tensors generalize vectors (1D) and matrices (2D) to arbitrary dimensions.
//! Essential for deep learning where we work with batches of multi-channel images.

/// A multi-dimensional array (tensor)
#[derive(Debug, Clone)]
pub struct Tensor {
    shape: Vec<usize>,
    data: Vec<f64>,
}

impl Tensor {
    /// Creates a new tensor with given shape and data
    pub fn new(shape: Vec<usize>, data: Vec<f64>) -> Self {
        let size: usize = shape.iter().product();
        assert_eq!(size, data.len(), "Data length must match tensor size");
        Self { shape, data }
    }

    /// Creates a zero tensor with given shape
    pub fn zeros(shape: Vec<usize>) -> Self {
        let size: usize = shape.iter().product();
        Self {
            shape,
            data: vec![0.0; size],
        }
    }

    /// Returns the shape of the tensor
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Returns the total number of elements
    pub fn size(&self) -> usize {
        self.data.len()
    }

    // TODO: Implement tensor operations:
    // - Indexing and slicing
    // - Reshaping
    // - Broadcasting
    // - Tensor contraction
    // - Element-wise operations
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tensor_creation() {
        let t = Tensor::zeros(vec![2, 3, 4]); // 2x3x4 tensor
        assert_eq!(t.size(), 24);
        assert_eq!(t.shape(), &[2, 3, 4]);
    }
}
