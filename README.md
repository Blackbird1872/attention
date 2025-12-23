# Attention Mechanism from Scratch

A NumPy-based implementation of the scaled dot-product attention mechanism with backpropagation, as described in ["Attention Is All You Need"](https://arxiv.org/abs/1706.03762).

## Features

- **Pure NumPy Implementation**: Self-contained attention head with manual backpropagation
- **Flexible Embedding System**: Token-to-vector mapping with encoder pipeline support
- **Positional Encoding**: Built-in support for positional information
- **Training Demo**: Complete example showing gradient descent in action
- **Interactive Notebook**: Jupyter notebook with visualization of training progress

## Installation

### Requirements

- Python 3.10+
- NumPy
- Pydantic (for embedding serialization)
- Matplotlib (for notebook visualizations)

### Setup

```bash
# Clone or download the repository
cd Attention

# Install dependencies
pip install numpy pydantic matplotlib
```

## Project Structure

```
Attention/
├── attention.py              # Core attention head implementation
├── __main__.py              # Training demonstration script
├── attention_demo.ipynb     # Interactive Jupyter notebook with visualizations
├── embedding/
│   ├── __init__.py
│   ├── embedder.py          # Flexible embedding manager
│   └── encoding/
│       ├── __init__.py
│       ├── encoder.py       # Encoder base class and positional encoding
│       └── registry.py      # Dynamic encoder creation system
└── README.md
```

## Quick Start

### Run the Training Demo

```bash
python __main__.py
```

This will train a single attention head to produce identity-like outputs, demonstrating:
- Initial forward pass
- 100 training iterations with backpropagation
- Final results with loss reduction summary

### Use the Jupyter Notebook

```bash
jupyter notebook attention_demo.ipynb
```

The notebook includes:
- Step-by-step walkthrough of the attention mechanism
- Training loop with progress tracking
- **Loss visualization chart** showing convergence over iterations

## Usage

### Basic Attention Head

```python
from attention import AttentionHead
import numpy as np

# Create attention head
attention = AttentionHead(d_model=512, d_k=64, d_v=64)

# Input: sequence of 10 tokens, each with 512-dim embedding
x = np.random.randn(10, 512)

# Forward pass
output = attention(x)  # Shape: (10, 64)
```

### Training with Backpropagation

```python
# Define loss gradient function
def mse_grad(y_pred, y_true):
    return 2 * (y_pred - y_true) / y_true.size

# Training loop
for epoch in range(100):
    # Forward pass
    output = attention(x)
    
    # Backward pass and weight update
    attention.backpropagate(target, mse_grad, lr=0.01)
```

### Embeddings with Positional Encoding

```python
from embedding.embedder import Embedder
from embedding.encoding import PositionEncoder

# Create embedder with positional encoding
embedder = Embedder(d_model=128, encoders=[PositionEncoder])

# Generate embeddings for tokens
tokens = ["hello", "world", "attention"]
embeddings = embedder(tokens)  # Shape: (3, 128)
```

## How It Works

### Attention Mechanism

The attention head implements scaled dot-product attention:

1. **Project inputs** to queries (Q), keys (K), and values (V):
   - Q = X @ W_q
   - K = X @ W_k  
   - V = X @ W_v

2. **Compute attention scores**: 
   - Scores = (Q @ K^T) / √d_k

3. **Apply softmax** to get attention weights:
   - Attention = softmax(Scores)

4. **Compute weighted output**:
   - Output = Attention @ V

### Backpropagation

The implementation includes full backpropagation through:
- Output layer gradients
- Softmax gradients (with proper Jacobian)
- Attention score gradients (with scaling)
- Query, key, and value projection gradients
- Weight matrix updates via gradient descent

### Embedding System

The `Embedder` class provides:
- Dictionary-based token-to-embedding mapping
- Automatic embedding generation for unknown tokens
- Encoder pipeline for transformations (e.g., positional encoding)
- Serialization to/from JSON format
- Batch operations with vectorized NumPy

## API Reference

### AttentionHead

**Constructor**: `AttentionHead(d_model: int, d_k: int, d_v: Optional[int] = None)`
- `d_model`: Input embedding dimension
- `d_k`: Query/key dimension
- `d_v`: Value dimension (defaults to `d_k`)

**Methods**:
- `__call__(x: np.ndarray) -> np.ndarray`: Forward pass
- `backpropagate(expected, loss_grad, lr=0.001) -> np.ndarray`: Backward pass with weight updates

### Embedder

**Constructor**: `Embedder(d_model: int = 8, encoders: List[type[Encoder]] = [], read_only: bool = False)`
- `d_model`: Embedding vector dimension
- `encoders`: List of encoder classes to apply in sequence
- `read_only`: Prevent manual embedding modifications

**Methods**:
- `__call__(tokens: Iterable) -> np.ndarray`: Get embeddings for tokens
- `add(tokens: Union[Hashable, List[Hashable]]) -> Embedder`: Add new tokens
- `save(path: str)`: Serialize to JSON file
- `load(path: str)`: Load from JSON file

### PositionEncoder

**Constructor**: `PositionEncoder(d_model: int)`

**Methods**:
- `encode(x: np.ndarray) -> np.ndarray`: Add positional information to embeddings
- `set_start_idx(start: int)`: Set custom starting position index

## Examples

### Training to Learn Identity Mapping

The included demo trains attention to produce identity-like outputs where each position attends primarily to itself:

```python
# Target: each token maps to itself
target = np.eye(seq_len, d_model)

# Train for 100 iterations
for i in range(100):
    output = attention(x)
    attention.backpropagate(target, mse_grad, lr=0.01)
```

### Custom Encoders

Create custom encoders by subclassing `Encoder`:

```python
from embedding.encoding import Encoder

class CustomEncoder(Encoder):
    _registry_name = "custom"
    
    def encode(self, x: np.ndarray) -> np.ndarray:
        # Your transformation here
        return x + some_transformation

# Register and use
from embedding.encoding import EncoderRegistry
EncoderRegistry.register("custom", CustomEncoder)
embedder = Embedder(d_model=128, encoders=[CustomEncoder])
```

## Mathematical Details

### Attention Formula

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

### Gradient Flow

Backpropagation follows the chain rule through:

1. **Output gradient**: $\frac{\partial L}{\partial \text{output}}$
2. **Value weights**: $\frac{\partial L}{\partial W_v} = X^T \cdot (A^T \cdot \frac{\partial L}{\partial \text{output}})$
3. **Softmax**: $\frac{\partial L}{\partial s_i} = a_i \cdot (\frac{\partial L}{\partial a_i} - \sum_j \frac{\partial L}{\partial a_j} \cdot a_j)$
4. **Query/Key weights**: Gradients through scaled dot-product attention

## Performance Notes

This is an educational implementation focused on clarity and correctness. For production use, consider:
- PyTorch or TensorFlow for GPU acceleration
- Optimized BLAS libraries for matrix operations
- Batch processing and vectorization optimizations

## Contributing

This is an educational project demonstrating attention mechanism fundamentals. Feel free to:
- Experiment with different architectures
- Add new encoder types
- Implement multi-head attention
- Try different loss functions and training strategies

## References

- Vaswani et al. (2017). ["Attention Is All You Need"](https://arxiv.org/abs/1706.03762)
- [The Illustrated Transformer](http://jalammar.github.io/illustrated-transformer/) by Jay Alammar

## License

Educational project - free to use and modify.
