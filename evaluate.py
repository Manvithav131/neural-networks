"""Evaluate the trained MNIST MLP and generate matplotlib plots.

Produces a single ``results/`` directory containing:
  * training_curves.png   -- loss & accuracy vs. epoch (train + val)
  * confusion_matrix.png  -- test-set confusion matrix
  * sample_predictions.png-- a grid of correct/incorrect test predictions
  * weights_layer1.png    -- 64 of the first hidden layer's weight vectors

Usage:
    python evaluate.py            # uses the CuPy (GPU) model by default
    python evaluate.py --cpu      # use the NumPy (CPU) model instead
"""

from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")  # headless backend (no display required)

import matplotlib.pyplot as plt
import numpy as np

OUTPUT_DIR = "results"


# --------------------------------------------------------------------------- #
# Data loading (NumPy, shared by both backends for plotting simplicity)
# --------------------------------------------------------------------------- #
def load_mnist_numpy(path: str, limit: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Could not find {path!r} in the working directory.")
    data = np.loadtxt(path, delimiter=",", dtype=np.float32)
    if limit is not None:
        data = data[:limit]
    y = data[:, 0].astype(np.int64)
    x = data[:, 1:] / 255.0
    return x, y


# --------------------------------------------------------------------------- #
# Plot 1: training loss & accuracy curves
# --------------------------------------------------------------------------- #
def load_history(path: str) -> dict:
    """Load a training history dict saved as JSON by train.py.

    Missing values default to NaN so plotting still works across backends
    that may not record every metric.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Could not find {path!r}. Run the corresponding training script "
            "first so it can save the per-epoch history."
        )

    import json

    with open(path) as f:
        hist = json.load(f)

    expected = ["train_loss", "train_acc", "val_loss", "val_acc"]
    for key in expected:
        if key not in hist:
            hist[key] = [float("nan")] * len(hist["train_loss"])
    return hist


def plot_training_curves(history: dict, path: str) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(epochs, history["train_loss"], "o-", label="Train loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-entropy loss")
    ax1.set_title("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, [a * 100 for a in history["train_acc"]], "o-", label="Train acc")
    if not all(np.isnan(v) for v in history["val_acc"]):
        ax2.plot(epochs, [a * 100 for a in history["val_acc"]], "s-", label="Validation acc")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.suptitle("Training progress")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  wrote {path}")


# --------------------------------------------------------------------------- #
# Plot 2: confusion matrix
# --------------------------------------------------------------------------- #
def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, path: str) -> None:
    num_classes = 10
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    # Row-normalize for better colour contrast.
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = cm.astype(float) / np.maximum(row_sums, 1)

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cm_norm, cmap="viridis", vmin=0, vmax=1)

    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xlabel("Predicted digit")
    ax.set_ylabel("True digit")
    ax.set_title("Confusion matrix (row-normalized)")

    # Annotate each cell with the raw count (and percentage if non-zero).
    thresh = 0.5
    for i in range(num_classes):
        for j in range(num_classes):
            val = cm_norm[i, j]
            label = f"{cm[i, j]}"
            if val > 0:
                label += f"\n{val * 100:.1f}%"
            ax.text(
                j, i, label,
                ha="center", va="center", fontsize=8,
                color="white" if val > thresh else "black",
            )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

    acc = np.mean(y_true == y_pred)
    print(f"  wrote {path}  (accuracy: {acc * 100:.2f}%)")


# --------------------------------------------------------------------------- #
# Plot 3: sample predictions grid
# --------------------------------------------------------------------------- #
def plot_sample_predictions(
    x: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, path: str, n: int = 24
) -> None:
    # Pick a mix of correct and incorrect predictions.
    correct = np.where(y_true == y_pred)[0]
    incorrect = np.where(y_true != y_pred)[0]

    rng = np.random.default_rng(0)
    picks = list(rng.choice(correct, size=n // 2, replace=False))
    if len(incorrect) >= n // 2:
        picks += list(rng.choice(incorrect, size=n // 2, replace=False))
    picks = np.array(picks)

    cols = 8
    rows = int(np.ceil(len(picks) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.6))
    axes = axes.ravel()

    for ax, idx in zip(axes, picks):
        img = x[idx].reshape(28, 28)
        ax.imshow(img, cmap="gray")
        is_correct = y_true[idx] == y_pred[idx]
        color = "green" if is_correct else "red"
        ax.set_title(f"T:{y_true[idx]} P:{y_pred[idx]}", fontsize=9, color=color)
        ax.axis("off")

    # Hide any unused subplots.
    for ax in axes[len(picks):]:
        ax.axis("off")

    fig.suptitle("Sample predictions (green = correct, red = wrong)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  wrote {path}")


# --------------------------------------------------------------------------- #
# Plot 4: learned first-layer features
# --------------------------------------------------------------------------- #
def plot_weights_layer1(weights: np.ndarray, path: str, n: int = 64) -> None:
    n = min(n, weights.shape[1])
    cols = 8
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 1.5))
    axes = axes.ravel()

    # Each column of W1 is a 784-d "feature detector" reshaped to 28x28.
    for i in range(n):
        img = weights[:, i].reshape(28, 28)
        axes[i].imshow(img, cmap="viridis")
        axes[i].axis("off")
    for ax in axes[n:]:
        ax.axis("off")

    fig.suptitle("First hidden-layer weights (reshaped to 28x28)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  wrote {path}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the trained MLP and make plots.")
    parser.add_argument(
        "--cpu", action="store_true",
        help="Use the NumPy (CPU) model instead of CuPy (GPU).",
    )
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if args.cpu:
        import mlp as m, train as t  # noqa: E401

        model_path = "mnist_model.npz"
        history_path = "mnist_history.json"
        print("Using NumPy (CPU) model")
        Model = m.MLP

        model = Model.load(model_path, [784, 128, 64, 10], activation="relu", weight_init="he")
        x_test, y_test = t.load_mnist("mnist_test.csv")
        y_pred = model.predict(x_test)

        weights1 = model.weights[0]

    else:
        import cupy as cp

        import mlp_cupy as mc, train_cupy as tc  # noqa: E401

        model_path = "mnist_model_cupy.npz"
        history_path = "mnist_history_cupy.json"
        print("Using CuPy (GPU) model")
        Model = mc.MLP

        x_test, y_test = tc.load_mnist("mnist_test.csv")
        model = Model.load(model_path, [784, 128, 64, 10], activation="relu", weight_init="he")
        y_pred = model.predict(x_test)

        weights1 = model.weights[0]

    # Load the full training history recorded during training.
    hist = load_history(history_path)

    # Bring tensors back to NumPy for matplotlib (handle CuPy vs NumPy).
    def to_numpy(a):
        arr = a.get() if hasattr(a, "get") else np.asarray(a)
        return arr

    y_test_np = to_numpy(y_test)
    y_pred_np = to_numpy(y_pred)
    x_test_np = to_numpy(x_test)
    weights1 = to_numpy(weights1)

    print("\nGenerating plots...")
    plot_training_curves(hist, os.path.join(OUTPUT_DIR, "training_curves.png"))
    plot_confusion_matrix(y_test_np, y_pred_np, os.path.join(OUTPUT_DIR, "confusion_matrix.png"))
    plot_sample_predictions(x_test_np, y_test_np, y_pred_np, os.path.join(OUTPUT_DIR, "sample_predictions.png"))
    plot_weights_layer1(weights1, os.path.join(OUTPUT_DIR, "weights_layer1.png"))

    print(f"\nDone. Plots saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
