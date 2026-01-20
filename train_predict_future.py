"""
Predict Future experiment.

Architecture:
- W_future: predicts x_after from x_before (B*V -> B*V, sparse)
- W_bidir: predicts target from (x_before + x_after) (B*V -> V, sparse)

Training:
- W_future trained with delta rule + contrastive (top-C per bank)
- W_bidir trained on actual x_after

Inference:
- x_after_pred = x_before @ W_future
- y = (x_before + x_after_pred) @ W_bidir
"""

import math
import numpy as np
from scipy.sparse import csr_matrix, coo_matrix, lil_matrix, hstack
import tiktoken
import time
import argparse


class DecayBuffer:
    def __init__(self, V=50257, B=5, Tmax=16):
        self.V = V
        self.B = B
        self.half_lives = np.geomspace(1, Tmax, B)
        self.Ls = math.log(2) / self.half_lives
        self.bank_lengths = np.array([round(h * 2) for h in self.half_lives])
        self.bank_starts = np.concatenate([[0], np.cumsum(self.bank_lengths[:-1])])
        self.bank_offsets = np.zeros(B, dtype=int)
        xlength = sum(self.bank_lengths)
        self.pos_to_bank = np.concatenate([np.full(length, bank_idx)
                                           for bank_idx, length in enumerate(self.bank_lengths)])
        self.gammas = 1 - np.concatenate([np.full(length, rate)
                                          for length, rate in zip(self.bank_lengths, self.Ls)])
        self.x = csr_matrix((np.zeros(xlength), np.arange(xlength), [0, xlength]),
                           shape=(1, B * V))

    def add_token(self, token):
        self.x.data *= self.gammas
        self.bank_offsets %= self.bank_lengths
        positions = self.bank_starts + self.bank_offsets
        self.x.data[positions] = self.Ls
        self.x.indices[positions] = self.pos_to_bank[positions] * self.V + token
        self.bank_offsets += 1

    def reset(self):
        self.x.data[:] = 0
        self.bank_offsets[:] = 0


class AfterBuffer:
    def __init__(self, V=50257, B=5, Tmax=16, max_after=6):
        self.V = V
        self.B = B
        self.max_after = max_after
        self.half_lives = np.geomspace(1, Tmax, B)
        self.Ls = math.log(2) / self.half_lives
        self.gammas = 1 - self.Ls
        self.one_over_gammas = 1.0 / self.gammas

        # Precompute the weight for the last position (max_after - 1)
        self.last_position_factors = self.Ls * (self.gammas ** (max_after - 1))

        # State: maintain current tokens and sparse representation
        self.tokens = []  # Will hold current after tokens
        self.x = csr_matrix((1, B * V), dtype=np.float32)

    def initialize(self, after_tokens):
        """Initialize with a list of after tokens."""
        self.tokens = list(after_tokens)
        if not after_tokens:
            self.x = csr_matrix((1, self.B * self.V), dtype=np.float32)
            return

        # Compute initial sparse representation
        n_after = len(after_tokens)
        distances = np.arange(n_after)
        decay_factors = self.Ls[:, np.newaxis] * (self.gammas[:, np.newaxis] ** distances)

        cols = []
        data = []
        for bank in range(self.B):
            for i, token in enumerate(after_tokens):
                cols.append(bank * self.V + token)
                data.append(decay_factors[bank, i])

        rows = np.zeros(len(cols), dtype=np.int32)
        cols = np.array(cols, dtype=np.int32)
        data = np.array(data, dtype=np.float32)
        self.x = csr_matrix((data, (rows, cols)), shape=(1, self.B * self.V), dtype=np.float32)

    def update(self, new_token):
        """Slide window forward: remove oldest token, add new token."""
        if not self.tokens:
            self.tokens = [new_token]
            self.initialize([new_token])
            return

        old_token = self.tokens[0]

        # Convert to COO for easier manipulation
        x_coo = self.x.tocoo()

        # Step 1: Remove contribution from position 0 (oldest token)
        # For each bank, subtract L_b from column (bank * V + old_token)
        new_rows = []
        new_cols = []
        new_data = []

        for i in range(len(x_coo.data)):
            col = x_coo.col[i]
            val = x_coo.data[i]
            bank = col // self.V
            token = col % self.V

            # If this is the old token, subtract L_b
            if token == old_token:
                val -= self.Ls[bank]

            # Step 2: Decay (divide by gamma for this bank)
            val *= self.one_over_gammas[bank]

            # Only keep if non-negligible
            # Use a threshold relative to L values to avoid accumulating errors
            # Minimum legitimate weight is ~0.001 (L_min * gamma^5), so 1e-6 is safe
            if abs(val) > 1e-6:
                new_rows.append(0)
                new_cols.append(col)
                new_data.append(val)

        # Step 3: Add new token at position max_after - 1
        # For each bank, add L_b * γ_b^(max_after-1) to column (bank * V + new_token)
        for bank in range(self.B):
            new_rows.append(0)
            new_cols.append(bank * self.V + new_token)
            new_data.append(self.last_position_factors[bank])

        # Rebuild sparse matrix
        if new_data:
            temp_coo = coo_matrix(
                (new_data, (new_rows, new_cols)),
                shape=(1, self.B * self.V),
                dtype=np.float32
            )
            # Sum duplicate entries
            temp_coo.sum_duplicates()
            self.x = temp_coo.tocsr()

            # Final cleanup: remove any near-zero entries that survived
            self.x.data[np.abs(self.x.data) < 1e-6] = 0
            self.x.eliminate_zeros()
        else:
            self.x = csr_matrix((1, self.B * self.V), dtype=np.float32)

        # Update token list
        self.tokens.pop(0)
        self.tokens.append(new_token)

    def reset(self):
        """Reset the buffer."""
        self.tokens = []
        self.x = csr_matrix((1, self.B * self.V), dtype=np.float32)


class PredictFutureModel:
    """
    Model that predicts future context from past context.
    """

    def __init__(self, V=50257, B=5, Tmax=16, after_window=6,
                 lr=0.01, C=1, max_nnz=100000, max_nnz_future=None, prune_every=100):
        self.V = V
        self.B = B
        self.after_window = after_window
        self.lr = lr
        self.C = C
        self.max_nnz = max_nnz
        self.max_nnz_future = max_nnz_future if max_nnz_future is not None else B * max_nnz
        self.max_nnz_pred = 5 * B * after_window  # 5x max possible nnz in x_after
        self.prune_every = prune_every

        self.before_buf = DecayBuffer(V, B, Tmax)
        self.after_buf = AfterBuffer(V, B, Tmax, max_after=after_window)

        # W_bidir: (2*B*V) -> V, predicts target from concatenated [before; after] context
        self.W_bidir = csr_matrix((2 * B * V, V), dtype=np.float32)

        # W_future: (B*V) -> (B*V), predicts future context from past
        self.W_future = csr_matrix((B * V, B * V), dtype=np.float32)

        # Gradient accumulators (applied every prune_every steps)
        self.grad_future_rows = []
        self.grad_future_cols = []
        self.grad_future_data = []
        self.grad_bidir_rows = []
        self.grad_bidir_cols = []
        self.grad_bidir_data = []

    def prune_pred(self, x_pred):
        """Prune prediction vector to max_nnz_pred entries."""
        if x_pred.nnz <= self.max_nnz_pred:
            return x_pred
        # Keep top entries by absolute value
        threshold = np.partition(np.abs(x_pred.data), -self.max_nnz_pred)[-self.max_nnz_pred]
        mask = np.abs(x_pred.data) >= threshold
        return csr_matrix(
            (x_pred.data[mask], x_pred.indices[mask], [0, np.sum(mask)]),
            shape=x_pred.shape, dtype=np.float32
        )

    def process_token(self, tokens, learn=True):
        """
        Process a window of tokens.
        tokens[0] is the target
        tokens[1:after_window+1] is the after context
        tokens[after_window+1] is the next token (for incremental buffer update)
        """
        if len(tokens) < self.after_window + 2:
            return None, None

        target = tokens[0]
        after_tokens = list(tokens[1:1 + self.after_window])
        next_token = tokens[self.after_window + 1]

        # Reinitialize after buffer each time
        # (Incremental update has bugs with repeated tokens due to sparse summed representation)
        self.after_buf.initialize(after_tokens)

        x_before = self.before_buf.x
        x_after = self.after_buf.x

        # === Train W_future: predict x_after from x_before ===
        if learn and x_before.nnz > 0 and x_after.nnz > 0:
            # Predict x_after
            x_after_pred = self.prune_pred(x_before @ self.W_future)

            # Debug: check value ranges (allow small floating point errors)
            if x_after_pred.nnz > 0 and (np.any(x_after_pred.data > 1.01) or np.any(x_after_pred.data < -0.01)):
                print(f"ERROR: x_after_pred significantly out of [0,1] range!")
                print(f"  x_before range: [{x_before.data.min():.4f}, {x_before.data.max():.4f}]")
                print(f"  x_after range: [{x_after.data.min():.4f}, {x_after.data.max():.4f}]")
                print(f"  x_after_pred range: [{x_after_pred.data.min():.4f}, {x_after_pred.data.max():.4f}]")
                print(f"  W_future range: [{self.W_future.data.min():.4f}, {self.W_future.data.max():.4f}]")
                import sys; sys.exit(1)

            x_before_idx = x_before.indices
            x_before_data = x_before.data
            x_after_idx = x_after.indices
            x_after_data = x_after.data

            all_rows = []
            all_cols = []
            all_data = []

            # Process each output bank separately
            for bank in range(self.B):
                bank_start = bank * self.V
                bank_end = (bank + 1) * self.V

                # Find actual x_after indices in this bank
                bank_mask = (x_after_idx >= bank_start) & (x_after_idx < bank_end)
                actual_in_bank = x_after_idx[bank_mask]
                actual_data_in_bank = x_after_data[bank_mask]

                # Strengthen connections to actual after-context tokens
                for idx, val in zip(actual_in_bank, actual_data_in_bank):
                    pred_val = x_after_pred[0, idx] if idx < x_after_pred.shape[1] and idx in x_after_pred.indices else 0
                    delta = self.lr * (val - pred_val)
                    all_rows.extend(x_before_idx)
                    all_cols.extend([idx] * len(x_before_idx))
                    all_data.extend(delta * x_before_data)

                # Suppress top-C competitors in this bank
                if self.C > 0 and x_after_pred.nnz > 0:
                    # Get predictions in this bank
                    pred_mask = (x_after_pred.indices >= bank_start) & (x_after_pred.indices < bank_end)
                    pred_in_bank_idx = x_after_pred.indices[pred_mask]
                    pred_in_bank_data = x_after_pred.data[pred_mask]

                    if len(pred_in_bank_idx) > 0:
                        # Find top-C that are not in actual
                        actual_set = set(actual_in_bank)
                        competitor_mask = np.array([idx not in actual_set for idx in pred_in_bank_idx])
                        competitor_idx = pred_in_bank_idx[competitor_mask]
                        competitor_data = pred_in_bank_data[competitor_mask]

                        if len(competitor_idx) > 0:
                            # Get top-C competitors
                            n_comp = min(self.C, len(competitor_idx))
                            top_c_pos = np.argpartition(competitor_data, -n_comp)[-n_comp:]
                            top_c_idx = competitor_idx[top_c_pos]
                            top_c_data = competitor_data[top_c_pos]

                            # Suppress (only if positive)
                            for idx, pred_val in zip(top_c_idx, top_c_data):
                                if pred_val > 0:
                                    delta = self.lr * (0 - pred_val)
                                    all_rows.extend(x_before_idx)
                                    all_cols.extend([idx] * len(x_before_idx))
                                    all_data.extend(delta * x_before_data)

            if all_rows:
                # Accumulate gradients for W_future (applied later in batch)
                self.grad_future_rows.extend(all_rows)
                self.grad_future_cols.extend(all_cols)
                self.grad_future_data.extend(all_data)

        # === Train W_bidir: predict target from [x_before; x_after_pred] ===
        # Use predicted future context to eliminate train/inference mismatch
        # Concatenate rather than add to preserve distinction between past and future
        x_after_pred = self.prune_pred(x_before @ self.W_future)
        x_combined_pred = hstack([x_before, x_after_pred], format='csr')

        y = x_combined_pred @ self.W_bidir

        if learn and x_combined_pred.nnz > 0:
            target_y = y[0, target] if target < y.shape[1] else 0

            x_idx = x_combined_pred.indices
            x_data = x_combined_pred.data

            # Strengthen target
            delta = self.lr * (1 - target_y)
            all_rows = list(x_idx)
            all_cols = [target] * len(x_idx)
            all_data = list(delta * x_data)

            # Suppress top-C competitors
            if self.C > 0 and y.nnz > 0:
                y_dense = y.toarray().flatten()
                y_dense[target] = -np.inf
                top_c_idx = np.argpartition(y_dense, -self.C)[-self.C:]
                top_c_idx = top_c_idx[y_dense[top_c_idx] > 0]

                for comp_idx in top_c_idx:
                    delta_comp = self.lr * (0 - y[0, comp_idx])
                    all_rows.extend(x_idx)
                    all_cols.extend([comp_idx] * len(x_idx))
                    all_data.extend(delta_comp * x_data)

            # Accumulate gradients for W_bidir (applied later in batch)
            self.grad_bidir_rows.extend(all_rows)
            self.grad_bidir_cols.extend(all_cols)
            self.grad_bidir_data.extend(all_data)

        # Compute rank using predicted x_after (matches training distribution)
        # This is y computed above with x_combined_pred
        if y.nnz > 0:
            target_score = y[0, target]
            n_greater = np.sum(y.data > target_score)
            if target_score <= 0:
                n_greater += self.V - y.nnz
            rank_pred = n_greater + 1
        else:
            rank_pred = self.V

        # Compute rank using oracle (actual) x_after
        # This shows upper bound performance if W_future were perfect
        x_combined_actual = hstack([x_before, x_after], format='csr')
        y_actual = x_combined_actual @ self.W_bidir

        if y_actual.nnz > 0:
            target_score_actual = y_actual[0, target]
            n_greater_actual = np.sum(y_actual.data > target_score_actual)
            if target_score_actual <= 0:
                n_greater_actual += self.V - y_actual.nnz
            rank_actual = n_greater_actual + 1
        else:
            rank_actual = self.V

        # Compute RMS error for W_future prediction
        # Compare x_after_pred to actual x_after
        diff = x_after - x_after_pred
        if diff.nnz > 0:
            rms_future = np.sqrt(np.mean(diff.data ** 2))
        else:
            rms_future = 0.0

        # Add token to buffer for next step
        self.before_buf.add_token(target)

        return rank_actual, rank_pred, rms_future

    def apply_and_prune_weights(self):
        """Apply accumulated gradients and prune weights to maintain sparsity."""
        # Apply accumulated W_future gradients
        if self.grad_future_rows:
            all_data_clean = np.array(self.grad_future_data, dtype=np.float32)
            all_data_clean = np.nan_to_num(all_data_clean, nan=0.0, posinf=0.0, neginf=0.0)
            grad = coo_matrix(
                (all_data_clean, (self.grad_future_rows, self.grad_future_cols)),
                shape=self.W_future.shape, dtype=np.float32
            )
            self.W_future = self.W_future + grad.tocsr()
            self.W_future.data = np.clip(self.W_future.data, 0.0, 2.0)
            # Clear accumulators
            self.grad_future_rows = []
            self.grad_future_cols = []
            self.grad_future_data = []

        # Apply accumulated W_bidir gradients
        if self.grad_bidir_rows:
            all_data_clean = np.array(self.grad_bidir_data, dtype=np.float32)
            all_data_clean = np.nan_to_num(all_data_clean, nan=0.0, posinf=0.0, neginf=0.0)
            grad = coo_matrix(
                (all_data_clean, (self.grad_bidir_rows, self.grad_bidir_cols)),
                shape=self.W_bidir.shape, dtype=np.float32
            )
            self.W_bidir = self.W_bidir + grad.tocsr()
            self.W_bidir.data = np.clip(self.W_bidir.data, 0.0, 2.0)
            # Clear accumulators
            self.grad_bidir_rows = []
            self.grad_bidir_cols = []
            self.grad_bidir_data = []

        # Prune W_bidir globally
        if self.W_bidir.nnz > self.max_nnz:
            threshold = np.partition(np.abs(self.W_bidir.data), -self.max_nnz)[-self.max_nnz]
            W_coo = self.W_bidir.tocoo()
            mask = np.abs(W_coo.data) >= threshold
            self.W_bidir = csr_matrix(
                (W_coo.data[mask], (W_coo.row[mask], W_coo.col[mask])),
                shape=self.W_bidir.shape, dtype=np.float32
            )

        # Prune W_future per bank
        if self.W_future.nnz > self.max_nnz_future:
            W_coo = self.W_future.tocoo()
            max_per_bank = self.max_nnz_future // self.B

            new_rows = []
            new_cols = []
            new_data = []

            for bank in range(self.B):
                bank_start = bank * self.V
                bank_end = (bank + 1) * self.V

                # Find entries in this output bank
                bank_mask = (W_coo.col >= bank_start) & (W_coo.col < bank_end)
                bank_rows = W_coo.row[bank_mask]
                bank_cols = W_coo.col[bank_mask]
                bank_data = W_coo.data[bank_mask]

                if len(bank_data) > max_per_bank:
                    # Keep top entries by absolute value
                    threshold = np.partition(np.abs(bank_data), -max_per_bank)[-max_per_bank]
                    keep_mask = np.abs(bank_data) >= threshold
                    new_rows.extend(bank_rows[keep_mask])
                    new_cols.extend(bank_cols[keep_mask])
                    new_data.extend(bank_data[keep_mask])
                else:
                    new_rows.extend(bank_rows)
                    new_cols.extend(bank_cols)
                    new_data.extend(bank_data)

            self.W_future = csr_matrix(
                (new_data, (new_rows, new_cols)),
                shape=self.W_future.shape, dtype=np.float32
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='TinyStoriesGPT2.npy')
    parser.add_argument('--max_steps', type=int, default=200000)
    parser.add_argument('--report_every', type=int, default=10000)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--C', type=int, default=1)
    parser.add_argument('--B', type=int, default=5)
    parser.add_argument('--max_nnz', type=int, default=100000)
    parser.add_argument('--max_nnz_future', type=int, default=None)
    parser.add_argument('--prune_every', type=int, default=100)
    parser.add_argument('--output_prefix', default='predict_future')
    args = parser.parse_args()

    max_nnz_future = args.max_nnz_future if args.max_nnz_future is not None else args.B * args.max_nnz

    print("=== Predict Future Experiment ===")
    print(f"Data: {args.data}")
    print(f"B={args.B} C={args.C} LR={args.lr}")
    print(f"max_nnz: W_bidir={args.max_nnz}, W_future={max_nnz_future}")
    print(f"max_steps={args.max_steps}")
    print("=" * 50)

    # Load data
    print("Loading data...")
    tokens = np.load(args.data).astype(np.int32)
    print(f"Loaded {len(tokens)} tokens")

    # Initialize model
    model = PredictFutureModel(
        V=50257, B=args.B, Tmax=16, after_window=6,
        lr=args.lr, C=args.C,
        max_nnz=args.max_nnz, max_nnz_future=max_nnz_future,
        prune_every=args.prune_every
    )

    enc = tiktoken.get_encoding('gpt2')
    start_time = time.time()

    model.before_buf.reset()
    model.after_buf.reset()

    ranks_actual = []
    ranks_pred = []
    rms_futures = []

    for step in range(args.max_steps):
        if step >= len(tokens) - model.after_window - 2:
            break

        # Pass 8 tokens: target, 6 after, 1 next (for incremental buffer update)
        window = tokens[step:step + model.after_window + 2]
        rank_actual, rank_pred, rms_future = model.process_token(list(window), learn=True)

        if rank_actual is not None:
            ranks_actual.append(rank_actual)
            ranks_pred.append(rank_pred)
            rms_futures.append(rms_future)

        # Apply gradients and prune weights periodically
        pruned = False
        if args.prune_every and (step + 1) % args.prune_every == 0:
            model.apply_and_prune_weights()
            pruned = True

        if (step + 1) % args.report_every == 0:
            elapsed = time.time() - start_time
            toks_per_sec = (step + 1) / elapsed

            median_actual = np.median(ranks_actual) if ranks_actual else 0
            top1_actual = 100 * np.mean([r == 1 for r in ranks_actual]) if ranks_actual else 0
            median_pred = np.median(ranks_pred) if ranks_pred else 0
            top1_pred = 100 * np.mean([r == 1 for r in ranks_pred]) if ranks_pred else 0
            mean_rms = np.mean(rms_futures) if rms_futures else 0

            prune_info = " [pruned]" if pruned else ""
            print(f"Step {step+1}: train rank={median_pred:.1f} top1={top1_pred:.1f}% | "
                  f"oracle rank={median_actual:.1f} top1={top1_actual:.1f}% | "
                  f"future_rms={mean_rms:.4f} | "
                  f"W_bidir={model.W_bidir.nnz} W_future={model.W_future.nnz} | "
                  f"{toks_per_sec:.0f} tok/s{prune_info}")

            ranks_actual = []
            ranks_pred = []
            rms_futures = []

        # Reset at document boundaries
        if tokens[step] == enc.encode('<|endoftext|>', allowed_special={'<|endoftext|>'})[0]:
            model.before_buf.reset()
            model.after_buf.reset()

    # Final save
    print("\nSaving weights...")
    prefix = args.output_prefix
    np.savez(f'{prefix}_W_bidir.npz',
             data=model.W_bidir.data, indices=model.W_bidir.indices,
             indptr=model.W_bidir.indptr, shape=model.W_bidir.shape)
    np.savez(f'{prefix}_W_future.npz',
             data=model.W_future.data, indices=model.W_future.indices,
             indptr=model.W_future.indptr, shape=model.W_future.shape)

    print("Done!")


if __name__ == "__main__":
    main()
