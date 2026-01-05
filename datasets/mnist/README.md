# MNIST Dataset

## Overview

The MNIST database of handwritten digits is a standard benchmark for machine learning algorithms.

- **Training set**: 60,000 examples
- **Test set**: 10,000 examples
- **Image size**: 28x28 pixels (grayscale)
- **Classes**: 10 (digits 0-9)

## Download Instructions

Due to size constraints, MNIST data is not included in the repository. Download it from:

### Official Source
[http://yann.lecun.com/exdb/mnist/](http://yann.lecun.com/exdb/mnist/)

Download these files:
- `train-images-idx3-ubyte.gz` (9.9 MB)
- `train-labels-idx1-ubyte.gz` (29 KB)
- `t10k-images-idx3-ubyte.gz` (1.6 MB)
- `t10k-labels-idx1-ubyte.gz` (5 KB)

### Alternative: CSV Format

For easier loading, you can use CSV versions:
- [Kaggle MNIST Dataset](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv)

Place downloaded files in this directory:
```
datasets/mnist/
├── train-images-idx3-ubyte.gz
├── train-labels-idx1-ubyte.gz
├── t10k-images-idx3-ubyte.gz
└── t10k-labels-idx1-ubyte.gz
```

## Data Format

### IDX Format (Original)
Binary format with magic numbers. See official documentation for parsing.

### CSV Format (Alternative)
Each row: `label,pixel0,pixel1,...,pixel783`
- First column: digit label (0-9)
- Remaining 784 columns: pixel values (0-255)

## Usage in Examples

```rust
// TODO: Create MNIST loader utility
// cargo run --example mnist_classification
```

## Citation

```
@article{lecun1998mnist,
  title={The MNIST database of handwritten digits},
  author={LeCun, Yann},
  journal={http://yann.lecun.com/exdb/mnist/},
  year={1998}
}
```
