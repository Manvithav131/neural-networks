"""Train a CuPy (GPU) MLP on the MNIST handwritten-digit dataset.

Usage:
    python train_cupy.py
"""

from __future__ import annotations

import os

import cupy as cp

from mlp_cupy import MLP

# Data files (expected in the current working directory).
TRAIN_CSV = "mnist_train.csv"
TEST_CSV = "mnist_test.csv"


def load_mnist(path: str, limit: int | None = None) -> tuple[cp.ndarray, cp.ndarray]:
    """Load MNIST CSV data onto the GPU.

    Returns (x, y) where x has shape (n, 784) with values in [0, 1] and y has
    shape (n,) with integer class labels. Both are CuPy device arrays.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Could not find {path!r} in the working directory.")

    # Load into CuPy directly (skips a CPU round-trip).
    data = cp.loadtxt(path, delimiter=",", dtype=cp.float32)

    if limit is not None:
        data = data[:limit]

    y = data[:, 0].astype(cp.int64)      # first column = label
    x = data[:, 1:] / 255.0              # remaining 784 columns = pixels
    return x, y


def main() -> None:
    dev = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    print(f"Using CUDA device: {dev}")

    print("Loading MNIST data...")
    x_train, y_train = load_mnist(TRAIN_CSV)
    x_test, y_test = load_mnist(TEST_CSV)
    print(f"  train: {x_train.shape}, test: {x_test.shape}")
    print(f"  classes: {cp.unique(y_train)}")

    # Hold out 10k training samples as a validation set.
    val_size = 10_000
    x_val, y_val = x_train[-val_size:], y_train[-val_size:]
    x_train, y_train = x_train[:-val_size], y_train[:-val_size]
    print(f"  after split - train: {x_train.shape}, val: {x_val.shape}")

    # 784 -> 128 -> 64 -> 10
    model = MLP([784, 128, 64, 10], activation="relu", weight_init="he", random_seed=42)

    print("\nTraining...")
    history = model.train(
        x_train,
        y_train,
        x_val=x_val,
        y_val=y_val,
        epochs=10,
        batch_size=512,
        learning_rate=0.2,
        momentum=0.9,
        l2_reg=1e-4,
    )

    # Evaluate on the held-out test set.
    test_acc = float(cp.mean(model.predict(x_test) == y_test))
    print(f"\nTest accuracy: {test_acc * 100:.2f}%")

    # Save the trained weights.
    model.save("mnist_model_cupy.npz")

    # Save the per-epoch history so evaluate.py can plot full curves.
    import json

    with open("mnist_history_cupy.json", "w") as f:
        json.dump(history, f)
    print("Saved training history to mnist_history_cupy.json")


if __name__ == "__main__":
    main()
