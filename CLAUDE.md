# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

InverseLaplace implements a sparse, multi-bank decay buffer system for predicting future context tokens in language models. The model learns to predict what tokens will appear next using exponentially-decaying memory banks at multiple timescales.

Core concept: Use past context (DecayBuffer) to predict future context (AfterBuffer), then use both to predict the target token.

## Commands

### Data Preparation
```bash
python prepare_data.py
```
Downloads TinyStories dataset, tokenizes with GPT-2, saves to `TinyStories_train.npy` and `TinyStories_valid.npy`.

### Training
```bash
python train_predict_future.py [options]
```
Key options:
- `--data`: Dataset path (default: `TinyStoriesGPT2.npy`)
- `--max_steps`: Training steps (default: 200000)
- `--lr`: Learning rate (default: 0.01)
- `--B`: Number of decay banks (default: 5)
- `--C`: Competitors to suppress (default: 1)
- `--max_nnz`: Max non-zeros in W_bidir (default: 100000)

### Testing
```bash
python test_after_buffer.py
```
Runs 7 tests for AfterBuffer correctness. Exit code 0 = pass.

### Profiling
```bash
python profile_training.py    # Performance bottlenecks
python memory_profile.py      # Memory leak detection
```

## Architecture

```
                    DecayBuffer (past)
                          │
                          ▼
            ┌─────────────────────────┐
            │       W_future          │ predicts future from past
            │    (B*V × B*V sparse)   │
            └─────────────────────────┘
                          │
                          ▼
                   x_after_pred
                          │
    ┌─────────────────────┴─────────────────────┐
    │           [x_before ; x_after_pred]        │ concatenated
    └───────────────────────────────────────────┘
                          │
                          ▼
            ┌─────────────────────────┐
            │        W_bidir          │ predicts target token
            │   (2*B*V × V sparse)    │
            └─────────────────────────┘
                          │
                          ▼
                    target token
```

### Key Classes

- **DecayBuffer**: Maintains past context with B banks of geometrically-spaced half-lives (1 to Tmax=16). Each bank holds weighted tokens that decay exponentially.

- **AfterBuffer**: Maintains future context window (6 tokens). Same bank structure as DecayBuffer. Supports sliding window updates.

- **PredictFutureModel**: Orchestrates training. Uses delta rule + contrastive learning (suppress top-C competitors per bank).

### Training Loop (`process_token`)
1. Initialize AfterBuffer with next 6 tokens
2. Train W_future: predict x_after from x_before, suppress competitors
3. Train W_bidir: predict target from [x_before; x_after_pred], suppress competitors
4. Update DecayBuffer with target token

### Key Constants
- V=50257 (GPT-2 vocab)
- B=5 banks with half-lives [1, 2, 4, 8, 16]
- Weights constrained to [0, 2], periodically pruned to max_nnz

## Dependencies
- numpy, scipy.sparse (core computation)
- tiktoken (GPT-2 tokenization)
- datasets (HuggingFace, for data loading)
- psutil (memory profiling)

## Output Files
Training produces `{prefix}_W_bidir.npz` and `{prefix}_W_future.npz` (scipy sparse format).
