"""Profile memory usage during training to detect leaks."""

import numpy as np
import psutil
import os
from train_predict_future import PredictFutureModel

def memory_profile():
    """Run training and monitor memory usage."""

    process = psutil.Process(os.getpid())

    # Load data
    print("Loading data...")
    tokens = np.load('TinyStories_train.npy').astype(np.int32)
    print(f"Loaded {len(tokens)} tokens")
    mem_after_load = process.memory_info().rss / 1024 / 1024
    print(f"Memory after load: {mem_after_load:.1f} MB")

    # Initialize model
    model = PredictFutureModel(
        V=50257, B=5, Tmax=16, after_window=6,
        lr=0.01, C=30,
        max_nnz=300000, prune_every=100
    )
    mem_after_init = process.memory_info().rss / 1024 / 1024
    print(f"Memory after model init: {mem_after_init:.1f} MB")

    model.before_buf.reset()
    model.after_buf.reset()

    # Run and monitor memory
    print("\nMonitoring memory during training...")
    print("Step\tMemory (MB)\tDelta (MB)\tW_bidir nnz\tW_future nnz")
    print("-" * 70)

    baseline_mem = mem_after_init
    last_mem = mem_after_init

    for step in range(10000):
        if step >= len(tokens) - model.after_window - 2:
            break

        window = tokens[step:step + model.after_window + 2]
        rank_actual, rank_pred, rms_future = model.process_token(list(window), learn=True)

        # Check memory every 500 steps
        if step % 500 == 0:
            current_mem = process.memory_info().rss / 1024 / 1024
            delta = current_mem - last_mem
            total_delta = current_mem - baseline_mem
            print(f"{step}\t{current_mem:.1f}\t\t+{delta:.1f}\t\t{model.W_bidir.nnz}\t\t{model.W_future.nnz}")
            last_mem = current_mem

    final_mem = process.memory_info().rss / 1024 / 1024
    print("-" * 70)
    print(f"\nFinal memory: {final_mem:.1f} MB")
    print(f"Total growth: {final_mem - baseline_mem:.1f} MB")
    print(f"Growth per 1000 steps: {(final_mem - baseline_mem) / 10:.1f} MB")

if __name__ == '__main__':
    memory_profile()
