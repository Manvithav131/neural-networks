"""A multi-layer perceptron (MLP) implemented from scratch using NumPy.

The network supports:
  * Arbitrary hidden-layer architectures (list of layer sizes).
  * ReLU hidden activations + softmax output (for classification).
  * Mini-batch stochastic gradient descent with momentum.
  * Standard cross-entropy loss.
  * Backpropagation computed manually (no autograd / no ML frameworks).

Everything (forward pass, backward pass, optimization) is vectorized with
NumPy, but the math is the classic neural-network derivation.
"""

from __future__ import annotations

import numpy as np


class MLP:
    """A feed-forward, fully-connected neural network."""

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

        rng = np.random.default_rng(random_seed)
        self.num_layers = len(layer_sizes) - 1  # number of weight matrices

        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []

        for i in range(self.num_layers):
            fan_in = layer_sizes[i]
            fan_out = layer_sizes[i + 1]

            if weight_init == "xavier":
                scale = np.sqrt(2.0 / (fan_in + fan_out))
            else:  # "he" (good for ReLU)
                scale = np.sqrt(2.0 / fan_in)

            w = rng.normal(0.0, scale, size=(fan_in, fan_out))
            b = np.zeros(fan_out)

            self.weights.append(w)
            self.biases.append(b)

    # ------------------------------------------------------------------ #
    # Activation helpers
    # ------------------------------------------------------------------ #
    def _activate(self, z: np.ndarray) -> np.ndarray:
        if self.activation == "relu":
            return np.maximum(0.0, z)
        if self.activation == "sigmoid":
            return 1.0 / (1.0 + np.exp(-z))
        if self.activation == "tanh":
            return np.tanh(z)
        raise ValueError(f"Unknown activation: {self.activation}")

    def _activate_deriv(self, z: np.ndarray, a: np.ndarray) -> np.ndarray:
        if self.activation == "relu":
            return (z > 0).astype(float)
        if self.activation == "sigmoid":
            return a * (1.0 - a)
        if self.activation == "tanh":
            return 1.0 - a**2
        raise ValueError(f"Unknown activation: {self.activation}")

    @staticmethod
    def _softmax(z: np.ndarray) -> np.ndarray:
        # Subtract the max per-row for numerical stability.
        z_stable = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z_stable)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    # ------------------------------------------------------------------ #
    # Forward pass
    # ------------------------------------------------------------------ #
    def forward(self, x: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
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

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return class predictions (indices 0-9)."""
        probs, _, _ = self.forward(x)
        return np.argmax(probs, axis=1)

    # ------------------------------------------------------------------ #
    # Backward pass (backpropagation)
    # ------------------------------------------------------------------ #
    def backward(
        self,
        probs: np.ndarray,
        y: np.ndarray,
        activations: list[np.ndarray],
        pre_activations: list[np.ndarray],
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Compute gradients of the cross-entropy loss w.r.t. all params.

        Returns:
            (grad_weights, grad_biases) lists aligned with the layers.
        """
        m = y.shape[0]
        grad_w = [np.empty_like(w) for w in self.weights]
        grad_b = [np.empty_like(b) for b in self.biases]

        # Output-layer gradient: for softmax + cross-entropy this simplifies
        # to (probs - onehot(y)) -- a very clean result.
        delta = probs - y  # shape (m, num_classes)

        # Walk backwards through the layers.
        for i in reversed(range(self.num_layers)):
            a_prev = activations[i]  # input to layer i
            grad_w[i] = a_prev.T @ delta / m
            grad_b[i] = np.sum(delta, axis=0) / m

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
    def _one_hot(self, y: np.ndarray, num_classes: int) -> np.ndarray:
        one_hot = np.zeros((y.shape[0], num_classes))
        one_hot[np.arange(y.shape[0]), y] = 1.0
        return one_hot

    def _cross_entropy(self, probs: np.ndarray, y: np.ndarray) -> float:
        # ``y`` may be integer labels (n,) or one-hot (n, k).
        if y.ndim == 2:
            labels = np.argmax(y, axis=1)
        else:
            labels = y
        m = labels.shape[0]
        eps = 1e-12
        # -log(prob of correct class), averaged over the batch.
        log_likelihood = -np.log(probs[np.arange(m), labels] + eps)
        return float(np.mean(log_likelihood))

    def train(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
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
        v_w = [np.zeros_like(w) for w in self.weights]
        v_b = [np.zeros_like(b) for b in self.biases]

        history: dict[str, list[float]] = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
        }

        for epoch in range(epochs):
            # Shuffle the training data each epoch for better convergence.
            idx = np.arange(n_samples)
            if shuffle:
                rng = np.random.default_rng()
                rng.shuffle(idx)

            epoch_loss = 0.0
            num_batches = 0

            for start in range(0, n_samples, batch_size):
                batch_idx = idx[start : start + batch_size]
                x_batch = x_train[batch_idx]
                y_batch = y_train_oh[batch_idx]

                # Forward + backward.
                probs, activations, pre_activations = self.forward(x_batch)
                grad_w, grad_b = self.backward(
                    probs, y_batch, activations, pre_activations
                )

                # Add L2 regularization gradient (if requested).
                if l2_reg > 0.0:
                    for g, w in zip(grad_w, self.weights):
                        g += l2_reg * w

                # Update with momentum.
                for i in range(self.num_layers):
                    v_w[i] = momentum * v_w[i] - learning_rate * grad_w[i]
                    v_b[i] = momentum * v_b[i] - learning_rate * grad_b[i]
                    self.weights[i] += v_w[i]
                    self.biases[i] += v_b[i]

                epoch_loss += self._cross_entropy(probs, y_batch)
                num_batches += 1

            # ------------ Epoch metrics ------------ #
            train_loss = epoch_loss / num_batches
            train_acc = float(np.mean(self.predict(x_train) == y_train))
            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)

            if x_val is not None and y_val is not None:
                val_probs, _, _ = self.forward(x_val)
                val_loss = self._cross_entropy(val_probs, y_val)
                val_acc = float(np.mean(self.predict(x_val) == y_val))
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
        """Save the model parameters to a .npz file."""
        params: dict[str, np.ndarray] = {}
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            params[f"W{i}"] = w
            params[f"b{i}"] = b
        np.savez(path, **params)
        print(f"Saved model to {path}")

    @classmethod
    def load(cls, path: str, layer_sizes: list[int], **kwargs) -> "MLP":
        """Load parameters from a .npz file into a new model."""
        model = cls(layer_sizes, **kwargs)
        data = np.load(path)
        for i in range(model.num_layers):
            model.weights[i] = data[f"W{i}"]
            model.biases[i] = data[f"b{i}"]
        return model
