"""A multi-layer perceptron (MLP) implemented from scratch using CuPy.

This is a GPU port of ``mlp.py``. CuPy mirrors the NumPy API, so the math is
unchanged — the only differences are:

  * ``numpy`` is replaced with ``cupy`` (imported as ``cp``), so all tensors
    live on the GPU and every operation runs on the CUDA device.
  * Shuffling uses ``cp.random.permutation`` (CuPy's ``default_rng`` does not
    implement an in-place ``shuffle`` for device arrays).

The network supports:
  * Arbitrary hidden-layer architectures (list of layer sizes).
  * ReLU hidden activations + softmax output (for classification).
  * Mini-batch stochastic gradient descent with momentum.
  * Standard cross-entropy loss.
  * Backpropagation computed manually (no autograd / no ML frameworks).
"""

from __future__ import annotations

import cupy as cp


class MLP:
    """A feed-forward, fully-connected neural network (GPU / CuPy)."""

    def __init__(
        self,
        layer_sizes: list[int],
        activation: str = "relu",
        weight_init: str = "he",
        random_seed: int | None = None,
    ) -> None:
        """Create the network and initialize its parameters.

        Args:
            layer_sizes: Sizes of every layer, INCLUDING the input and output
                layers, e.g. ``[784, 128, 64, 10]``.
            activation: Hidden-layer activation function ("relu", "sigmoid",
                or "tanh").
            weight_init: Weight initialization scheme ("he" or "xavier").
            random_seed: Optional seed for reproducible initialization.
        """
        self.layer_sizes = list(layer_sizes)
        self.activation = activation
        self.weight_init = weight_init

        self.num_layers = len(layer_sizes) - 1  # number of weight matrices

        # Seed the global CuPy RNG for reproducible initialization.
        if random_seed is not None:
            cp.random.seed(random_seed)

        self.weights: list[cp.ndarray] = []
        self.biases: list[cp.ndarray] = []

        for i in range(self.num_layers):
            fan_in = layer_sizes[i]
            fan_out = layer_sizes[i + 1]

            if weight_init == "xavier":
                scale = float(cp.sqrt(2.0 / (fan_in + fan_out)))
            else:  # "he" (good for ReLU)
                scale = float(cp.sqrt(2.0 / fan_in))

            w = cp.random.normal(0.0, scale, size=(fan_in, fan_out))
            b = cp.zeros(fan_out)

            self.weights.append(w)
            self.biases.append(b)

    # ------------------------------------------------------------------ #
    # Activation helpers
    # ------------------------------------------------------------------ #
    def _activate(self, z: cp.ndarray) -> cp.ndarray:
        if self.activation == "relu":
            return cp.maximum(0.0, z)
        if self.activation == "sigmoid":
            return 1.0 / (1.0 + cp.exp(-z))
        if self.activation == "tanh":
            return cp.tanh(z)
        raise ValueError(f"Unknown activation: {self.activation}")

    def _activate_deriv(self, z: cp.ndarray, a: cp.ndarray) -> cp.ndarray:
        if self.activation == "relu":
            return (z > 0).astype(cp.float32 if z.dtype == cp.float32 else float)
        if self.activation == "sigmoid":
            return a * (1.0 - a)
        if self.activation == "tanh":
            return 1.0 - a**2
        raise ValueError(f"Unknown activation: {self.activation}")

    @staticmethod
    def _softmax(z: cp.ndarray) -> cp.ndarray:
        # Subtract the max per-row for numerical stability.
        z_stable = z - cp.max(z, axis=1, keepdims=True)
        exp_z = cp.exp(z_stable)
        return exp_z / cp.sum(exp_z, axis=1, keepdims=True)

    # ------------------------------------------------------------------ #
    # Forward pass
    # ------------------------------------------------------------------ #
    def forward(self, x: cp.ndarray) -> tuple[cp.ndarray, list[cp.ndarray], list[cp.ndarray]]:
        """Run the forward pass.

        Returns:
            tuple of (probs, activations, pre_activations) where
            ``activations[l]`` is the output of layer ``l`` (after the
            non-linearity) and ``pre_activations[l]`` is ``z = W x + b``.
        """
        activations = [x]            # a[0] = input
        pre_activations = []         # z values for each layer

        a = x
        for i in range(self.num_layers):
            z = a @ self.weights[i] + self.biases[i]
            pre_activations.append(z)
            if i == self.num_layers - 1:   # output layer -> softmax
                a = self._softmax(z)
            else:                          # hidden layer -> non-linearity
                a = self._activate(z)
            activations.append(a)

        return a, activations, pre_activations

    def predict(self, x: cp.ndarray) -> cp.ndarray:
        """Return class predictions (indices 0-9)."""
        probs, _, _ = self.forward(x)
        return cp.argmax(probs, axis=1)

    # ------------------------------------------------------------------ #
    # Backward pass (backpropagation)
    # ------------------------------------------------------------------ #
    def backward(
        self,
        probs: cp.ndarray,
        y: cp.ndarray,
        activations: list[cp.ndarray],
        pre_activations: list[cp.ndarray],
    ) -> tuple[list[cp.ndarray], list[cp.ndarray]]:
        """Compute gradients of the cross-entropy loss w.r.t. all params.

        Returns:
            (grad_weights, grad_biases) lists aligned with the layers.
        """
        m = y.shape[0]
        grad_w = [cp.empty_like(w) for w in self.weights]
        grad_b = [cp.empty_like(b) for b in self.biases]

        # Output-layer gradient: for softmax + cross-entropy this simplifies
        # to (probs - onehot(y)) -- a very clean result.
        delta = probs - y  # shape (m, num_classes)

        # Walk backwards through the layers.
        for i in reversed(range(self.num_layers)):
            a_prev = activations[i]  # input to layer i
            grad_w[i] = a_prev.T @ delta / m
            grad_b[i] = cp.sum(delta, axis=0) / m

            if i > 0:
                # Propagate the error to the previous layer.
                delta = delta @ self.weights[i].T
                z_prev = pre_activations[i - 1]
                a_prev_act = activations[i]
                delta = delta * self._activate_deriv(z_prev, a_prev_act)

        return grad_w, grad_b

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    def _one_hot(self, y: cp.ndarray, num_classes: int) -> cp.ndarray:
        one_hot = cp.zeros((y.shape[0], num_classes))
        one_hot[cp.arange(y.shape[0]), y] = 1.0
        return one_hot

    def _cross_entropy(self, probs: cp.ndarray, y: cp.ndarray) -> float:
        # ``y`` may be integer labels (n,) or one-hot (n, k).
        if y.ndim == 2:
            labels = cp.argmax(y, axis=1)
        else:
            labels = y
        m = labels.shape[0]
        eps = 1e-12
        # -log(prob of correct class), averaged over the batch.
        log_likelihood = -cp.log(probs[cp.arange(m), labels] + eps)
        return float(cp.mean(log_likelihood))

    def train(
        self,
        x_train: cp.ndarray,
        y_train: cp.ndarray,
        x_val: cp.ndarray | None = None,
        y_val: cp.ndarray | None = None,
        epochs: int = 10,
        batch_size: int = 64,
        learning_rate: float = 0.1,
        momentum: float = 0.9,
        l2_reg: float = 0.0,
        shuffle: bool = True,
        verbose: bool = True,
    ) -> dict[str, list[float]]:
        """Train the network with mini-batch SGD + momentum.

        Returns a history dict with per-epoch loss/accuracy metrics.
        """
        n_samples = x_train.shape[0]
        num_classes = self.weights[-1].shape[1]
        y_train_oh = self._one_hot(y_train, num_classes)

        # Momentum velocity buffers, one per weight/bias matrix.
        v_w = [cp.zeros_like(w) for w in self.weights]
        v_b = [cp.zeros_like(b) for b in self.biases]

        history: dict[str, list[float]] = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
        }

        for epoch in range(epochs):
            # Shuffle the training data each epoch for better convergence.
            # We shuffle array indices and gather, which is GPU-efficient.
            if shuffle:
                idx = cp.random.permutation(n_samples)
            else:
                idx = cp.arange(n_samples)

            n_batches = (n_samples + batch_size - 1) // batch_size
            epoch_loss_sum = cp.float64(0.0)
            epoch_correct = cp.int64(0)

            for start in range(0, n_samples, batch_size):
                batch_idx = idx[start : start + batch_size]
                x_batch = x_train[batch_idx]
                y_batch = y_train_oh[batch_idx]

                # Forward + backward.
                probs, activations, pre_activations = self.forward(x_batch)
                grad_w, grad_b = self.backward(
                    probs, y_batch, activations, pre_activations
                )

                # Accumulate loss & accuracy ON DEVICE (avoid per-batch
                # GPU->CPU syncs; only a handful of Python-side numbers).
                y_labels = cp.argmax(y_batch, axis=1)
                preds = cp.argmax(probs, axis=1)
                batch_size_actual = x_batch.shape[0]
                eps = cp.float64(1e-12)
                epoch_loss_sum += cp.sum(
                    -cp.log(probs[cp.arange(batch_size_actual), y_labels] + eps)
                )
                epoch_correct += cp.sum(preds == y_labels)

                # Update with momentum -- in-place to minimize allocations.
                for i in range(self.num_layers):
                    # Fused: v = m*v - lr*(g + l2*w);  w += v
                    g = grad_w[i]
                    if l2_reg > 0.0:
                        g = g + l2_reg * self.weights[i]
                    v_w[i] *= momentum
                    v_w[i] -= learning_rate * g
                    self.weights[i] += v_w[i]

                    gb = grad_b[i]
                    v_b[i] *= momentum
                    v_b[i] -= learning_rate * gb
                    self.biases[i] += v_b[i]

            # ------------ Epoch metrics (single sync at the end) ------------ #
            train_loss = float(epoch_loss_sum) / n_samples
            train_acc = float(epoch_correct) / n_samples
            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)

            if x_val is not None and y_val is not None:
                val_probs, _, _ = self.forward(x_val)
                val_loss = self._cross_entropy(val_probs, y_val)
                val_acc = float(cp.mean(cp.argmax(val_probs, axis=1) == y_val))
                history["val_loss"].append(val_loss)
                history["val_acc"].append(val_acc)
            else:
                history["val_loss"].append(float("nan"))
                history["val_acc"].append(float("nan"))

            if verbose:
                msg = (
                    f"Epoch {epoch + 1}/{epochs} - "
                    f"loss: {train_loss:.4f} - acc: {train_acc:.4f}"
                )
                if x_val is not None and y_val is not None:
                    msg += f" - val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f}"
                print(msg)

        return history

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, path: str) -> None:
        """Save the model parameters to a CuPy .npz file."""
        params: dict[str, cp.ndarray] = {}
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            params[f"W{i}"] = w
            params[f"b{i}"] = b
        cp.savez(path, **params)
        print(f"Saved model to {path}")

    @classmethod
    def load(cls, path: str, layer_sizes: list[int], **kwargs) -> "MLP":
        """Load parameters from a CuPy .npz file into a new model."""
        model = cls(layer_sizes, **kwargs)
        data = cp.load(path)
        for i in range(model.num_layers):
            model.weights[i] = data[f"W{i}"]
            model.biases[i] = data[f"b{i}"]
        return model
