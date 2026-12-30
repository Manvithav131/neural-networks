# Neural Networks From Scratch — MNIST MLP

A multi-layer perceptron (MLP) for handwritten-digit recognition on
[MNIST](http://yann.lecun.com/exdb/mnist/), implemented **from scratch** using
only NumPy (and a CuPy/GPU port). There is no TensorFlow, PyTorch, or autograd —
the forward pass, backpropagation, and optimizer are all written by hand and
vectorized.

## Overview

| Aspect | Detail |
|---|---|
| Task | Classify 28×28 grayscale digits (0–9) |
| Architecture | 784 → 128 → 64 → 10 |
| Hidden activation | ReLU |
| Output layer | Softmax |
| Loss | Cross-entropy |
| Optimizer | Mini-batch SGD + momentum (L2 optional) |
| Weight init | He (or Xavier) |
| Accuracy | **~97.5%** test accuracy |
| Backends | NumPy (CPU) **and** CuPy (GPU) |

## Files

| File | Purpose |
|---|---|
| `mlp.py` | NumPy (CPU) implementation of the `MLP` class |
| `mlp_cupy.py` | CuPy (GPU) port of the same network |
| `train.py` | Train the CPU model (loads MNIST, splits validation, saves weights) |
| `train_cupy.py` | Train the GPU model |
| `evaluate.py` | Generate matplotlib plots (confusion matrix, curves, …) |
| `benchmark.py` | Time CPU vs. GPU training and report the speedup |
| `mnist_train.csv` / `mnist_test.csv` | The dataset (60k / 10k samples) |
| `mnist_model.npz` / `mnist_model_cupy.npz` | Saved trained weights |
| `results/` | Generated evaluation plots |

## Setup

Python 3.14 is used with a virtualenv at `.venv`. Dependencies
(`numpy`, `cupy`, `matplotlib`) are already installed there — activate it
and you're ready to go:

```bash
source .venv/bin/activate
```

> If you need to (re)install packages:
> ```bash
> pip install numpy cupy matplotlib
> ```
> CuPy additionally requires an NVIDIA GPU and a compatible CUDA toolkit.

## Usage

### Train (CPU / NumPy)

```bash
python train.py
```

Runs 10 epochs at batch size 64 and saves `mnist_model.npz`.

### Train (GPU / CuPy)

```bash
python train_cupy.py
```

Runs 10 epochs at batch size 512 and saves `mnist_model_cupy.npz`. The first
run in a process may take a moment as CUDA kernels and cuBLAS handles are
initialized lazily.

### Evaluate & plot

```bash
python evaluate.py          # uses the GPU model by default
python evaluate.py --cpu    # uses the CPU model instead
```

Writes four figures into `results/`:

- **`training_curves.png`** — loss and accuracy vs. epoch (train + validation).
- **`confusion_matrix.png`** — row-normalized test confusion matrix with raw
  counts and percentages.
- **`sample_predictions.png`** — a grid of test digits, green for correct and
  red for wrong predictions.
- **`weights_layer1.png`** — 64 learned first-hidden-layer weight vectors,
  reshaped back to 28×28 to reveal learned stroke/digit-like patterns.

![Training curves](results/training_curves.png)

![Confusion matrix](results/confusion_matrix.png)

![Sample predictions](results/sample_predictions.png)

![First-layer weights](results/weights_layer1.png)

*(regenerate with `python evaluate.py` if any image doesn't render here)*

### Benchmark CPU vs. GPU

```bash
python benchmark.py
```

## How the network works

A forward pass computes, for each layer `l`:

```
z = W_l · a_{l-1} + b_l
a = activation(z)        # ReLU for hidden layers
a_out = softmax(z)       # output layer
```

Training minimizes cross-entropy loss with **backpropagation**. Because the
output layer uses a softmax with cross-entropy, its error signal simplifies
to the elegant `probs - one_hot(y)`. Errors propagate backwards through each
layer via `Wᵀ` multiplied by the activation derivative, and gradient descent
(with momentum) updates the weights.

The `MLP` class exposes a small, readable API:

```python
from mlp import MLP  # or mlp_cupy for GPU

model = MLP([784, 128, 64, 10], activation="relu", random_seed=42)

history = model.train(
    x_train, y_train,
    x_val=x_val, y_val=y_val,
    epochs=10, batch_size=64, learning_rate=0.1, momentum=0.9, l2_reg=1e-4,
)

preds = model.predict(x_test)
```

### Configurable options

- **Architecture** — pass any `layer_sizes` list, e.g. `[784, 512, 256, 10]`.
- **Activation** — `"relu"` (default), `"sigmoid"`, or `"tanh"`.
- **Weight init** — `"he"` (default) or `"xavier"`.
- **Hyperparameters** — `learning_rate`, `momentum`, `l2_reg`, `batch_size`,
  `epochs`, `shuffle`.

## Performance notes

The GPU version is much faster than the CPU for the same model. Key lessons
learned during optimization (see `benchmark.py` for live numbers):

1. **Batch size matters on GPU.** Small batches (64) leave the GTX 1650 idle
   between kernel launches. A batch of 512 gives ~3× better throughput, but
   requires scaling `learning_rate` up (fewer optimizer steps per epoch).
2. **Avoid per-batch GPU→CPU synchronization.** Accumulating loss and accuracy
   *on the device* and syncing once per epoch removes ~100 stalls per epoch.
3. **Reuse intermediate tensors** (in-place momentum updates) to reduce
   allocations and kernel count.

Measured on an NVIDIA GeForce GTX 1650:

| Backend | Time / epoch | Speedup |
|---|---|---|
| NumPy (CPU) | ~64 s | 1× |
| CuPy (GPU) | ~1.7 s | **~36×** |

## License / credits

Educational project — feel free to use and adapt. MNIST data © Yann LeCun,
Corinna Cortes, Christopher J.C. Burges.
