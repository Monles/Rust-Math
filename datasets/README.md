# Datasets

This directory contains example datasets for testing and demonstrating the library.

## Directory Structure

```
datasets/
├── mnist/           # MNIST handwritten digits dataset
│   └── README.md    # Download instructions
├── iris/            # Iris flower classification dataset
│   └── iris.csv     # Small dataset included
└── synthetic/       # Synthetic datasets for testing
    └── README.md    # Generation scripts
```

## Available Datasets

### MNIST (Handwritten Digits)
- **Size**: 60,000 training images, 10,000 test images
- **Format**: 28x28 grayscale images
- **Classes**: 10 (digits 0-9)
- **Use**: Image classification, neural network training
- **Download**: See `mnist/README.md`

### Iris Dataset
- **Size**: 150 samples
- **Features**: 4 (sepal length/width, petal length/width)
- **Classes**: 3 (setosa, versicolor, virginica)
- **Use**: Classification, testing algorithms
- **Status**: Included in repository

### Synthetic Datasets
- **Linear regression data**: Simple linear relationships
- **XOR problem**: Non-linearly separable binary classification
- **Clustering data**: Multi-cluster point clouds
- **Use**: Testing and educational demonstrations
- **Status**: Generated on-the-fly (see examples)

## Using Datasets

Datasets are used by example programs in the `examples/` directory:

```bash
# Run example with dataset
cargo run --example mnist_classification

# Generate synthetic data
cargo run --example generate_synthetic_data
```

## Adding New Datasets

To add a new dataset:

1. Create a subdirectory: `datasets/your_dataset/`
2. Add data files or download scripts
3. Create a README.md with format description
4. Add loading utilities in `examples/` if needed

## License Notes

- **MNIST**: Yann LeCun (public domain)
- **Iris**: R.A. Fisher (public domain)
- **Synthetic**: Generated data (no restrictions)
