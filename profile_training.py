"""Profile the training to find bottlenecks."""

import cProfile
import pstats
import numpy as np
import sys
from io import StringIO

# Import the training model
from train_predict_future import PredictFutureModel

def profile_training():
    """Run training for a few steps with profiling."""

    # Load data
    print("Loading data...")
    tokens = np.load('TinyStories_train.npy').astype(np.int32)
    print(f"Loaded {len(tokens)} tokens")

    # Initialize model with same params as main training
    model = PredictFutureModel(
        V=50257, B=5, Tmax=16, after_window=6,
        lr=0.01, C=30,
        max_nnz=300000, prune_every=100
    )

    model.before_buf.reset()
    model.after_buf.reset()

    # Run 1000 steps with profiling
    print("\nProfiling 1000 training steps...")

    profiler = cProfile.Profile()
    profiler.enable()

    for step in range(1000):
        if step >= len(tokens) - model.after_window - 2:
            break

        window = tokens[step:step + model.after_window + 2]
        rank_actual, rank_pred, rms_future = model.process_token(list(window), learn=True)

        # Apply gradients and prune every 100 steps (matching main training)
        if (step + 1) % 100 == 0:
            model.apply_and_prune_weights()

    profiler.disable()

    # Print profiling results
    print("\n" + "="*80)
    print("PROFILING RESULTS (sorted by cumulative time)")
    print("="*80)

    s = StringIO()
    ps = pstats.Stats(profiler, stream=s)
    ps.strip_dirs()
    ps.sort_stats('cumulative')
    ps.print_stats(40)  # Top 40 functions
    print(s.getvalue())

    print("\n" + "="*80)
    print("PROFILING RESULTS (sorted by time per call)")
    print("="*80)

    s = StringIO()
    ps = pstats.Stats(profiler, stream=s)
    ps.strip_dirs()
    ps.sort_stats('time')
    ps.print_stats(40)  # Top 40 functions
    print(s.getvalue())

if __name__ == '__main__':
    profile_training()
