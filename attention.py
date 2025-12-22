import numpy as np
import math


def get_positional_encoding_component(pos, dim):
    i = dim // 2
    if dim % 2 == 0:
        return math.sin(pos / (10000 ** ((2 * i) / d_model)))
    else:
        return math.cos(pos / (10000 ** ((2 * i) / d_model)))


def get_positional_encoding(pos):
    return np.array([get_positional_encoding_component(pos, i) for i in range(d_model)])


d_model = 8
seq_len = 4

# Create a sequence of tokens (seq_len x d_model)
x = np.random.rand(seq_len, d_model)

# Add positional encoding to each token
for pos in range(seq_len):
    x[pos] = x[pos] + get_positional_encoding(pos)

d_k = 8
d_v = 8

# Use Xavier initialization: randn with proper scaling
w_k = np.random.randn(d_model, d_k) * np.sqrt(2.0 / (d_model + d_k))
w_q = np.random.randn(d_model, d_k) * np.sqrt(2.0 / (d_model + d_k))

w_v = np.random.randn(d_model, d_v) * np.sqrt(2.0 / (d_model + d_v))

# Compute Q, K, V for entire sequence (seq_len x d_k/d_v)
k = x @ w_k
q = x @ w_q

v = x @ w_v

# Attention scores: (seq_len x d_k) @ (d_k x seq_len) = (seq_len x seq_len)
s = q @ k.T / math.sqrt(d_k)


def softmax(x):
    e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e_x / np.sum(e_x, axis=-1, keepdims=True)


# Apply softmax to get attention weights (seq_len x seq_len)
s_softmax = softmax(s)

# Apply attention weights to values: (seq_len x seq_len) @ (seq_len x d_v) = (seq_len x d_v)
output = s_softmax @ v

print("Attention weights:")
print(s_softmax)
print("\nOutput:")
print(output)
