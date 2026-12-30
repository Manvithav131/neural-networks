"""Benchmark CPU (NumPy) vs GPU (CuPy) MLP training.

Times a fixed number of epochs for each backend and prints a comparison.
Warms up the GPU first (CUDA context init is lazily done).
"""

from __future__ import annotations

import time

import numpy as np

import cupy as cp

from mlp import MLP as MLP_CPU
from mlp_cupy import MLP as MLP_GPU
from train import load_mnist as load_mnist_cpu
from train_cupy import load_mnist as load_mnist_gpu


def time_cpu(x_train, y_train, epochs: int = 3) -> float:
    model = MLP_CPU([784, 128, 64, 10], activation="relu", weight_init="he", random_seed=42)
    t0 = time.perf_counter()
    model.train(
        x_train, y_train,
        epochs=epochs, batch_size=64, learning_rate=0.1, momentum=0.9,
        l2_reg=1e-4, verbose=False,
    )
    return time.perf_counter() - t0


def time_gpu(x_train, y_train, epochs: int = 3, warmup: bool = True) -> float:
    model = MLP_GPU([784, 128, 64, 10], activation="relu", weight_init="he", random_seed=42)
    if warmup:
        # Warmup: initialize lazy CUDA kernels / cublas handles.
        model.train(
            x_train[:1024], y_train[:1024],
            epochs=1, batch_size=512, learning_rate=0.2, momentum=0.9,
            l2_reg=1e-4, verbose=False,
        )
        cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()
    model.train(
        x_train, y_train,
        epochs=epochs, batch_size=512, learning_rate=0.2, momentum=0.9,
        l2_reg=1e-4, verbose=False,
    )
    cp.cuda.Stream.null.synchronize()
    return time.perf_counter() - t0


def main() -> None:
    epochs = 3

    print("Loading data (CPU + GPU)...")
    x_train_cpu, y_train_cpu = load_mnist_cpu("mnist_train.csv")
    x_train_gpu, y_train_gpu = load_mnist_gpu("mnist_train.csv")
    print(f"  CPU train: {x_train_cpu.shape} {x_train_cpu.dtype}")
    print(f"  GPU train: {x_train_gpu.shape} {x_train_gpu.dtype}")

    print(f"\nBenchmarking {epochs} epochs each...\n")

    cpu_s = time_cpu(x_train_cpu, y_train_cpu, epochs=epochs)
    print(f"CPU (NumPy)  : {cpu_s:8.3f}s  ({cpu_s / epochs:.3f}s/epoch)")

    gpu_s = time_gpu(x_train_gpu, y_train_gpu, epochs=epochs)
    print(f"GPU (CuPy)   : {gpu_s:8.3f}s  ({gpu_s / epochs:.3f}s/epoch)")

    speedup = cpu_s / gpu_s
    print(f"\nSpeedup (CPU/GPU): {speedup:.2f}x")


if __name__ == "__main__":
    main()
