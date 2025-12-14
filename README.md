# KMeans-CPP

A fast C++ implementation of the KMeans clustering algorithm with Python bindings using pybind11.

## Features

- Batch and Mini-Batch KMeans modes
- Configurable tolerance for convergence
- Efficient squared distance calculations
- Python bindings for easy integration

## Installation

### From Source

```bash
pip install setuptools pybind11
python setup.py build_ext --inplace
pip install .
```

### From PyPI (once published)

```bash
pip install kmeans-cpp
```

## Usage

```python
import kmeans_cpp

# Data: list of lists
data = [
    [1.0, 2.0],
    [1.1, 2.1],
    [10.0, 10.0],
    [10.1, 10.1]
]

# Create model
model = kmeans_cpp.KMeans(k=2, mode=kmeans_cpp.KMeansMode.BATCH)

# Fit
model.fit(data)

# Predict
labels = model.predict(data)
print("Labels:", labels)

# Centroids
print("Centroids:", model.centroids)
```

## Testing

Run the tests:

```bash
python -m unittest discover tests
```

## Building

To build the extension:

```bash
python setup.py build_ext --inplace
```

## License

MIT License

## Contributing

Contributions are welcome! Please open an issue or submit a pull request.