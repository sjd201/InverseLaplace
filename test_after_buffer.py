import numpy as np
from scipy.sparse import csr_matrix
import math
import sys

# Import the AfterBuffer class
sys.path.insert(0, '.')
from train_predict_future import AfterBuffer


def compute_expected(tokens, V=50257, B=5, Tmax=16):
    """Compute expected sparse representation from scratch."""
    if not tokens:
        return csr_matrix((1, B * V), dtype=np.float32)

    half_lives = np.geomspace(1, Tmax, B)
    Ls = np.log(2) / half_lives
    gammas = 1 - Ls

    n_after = len(tokens)
    distances = np.arange(n_after)
    decay_factors = Ls[:, np.newaxis] * (gammas[:, np.newaxis] ** distances)

    cols = []
    data = []
    for bank in range(B):
        for i, token in enumerate(tokens):
            cols.append(bank * V + token)
            data.append(decay_factors[bank, i])

    rows = np.zeros(len(cols), dtype=np.int32)
    cols = np.array(cols, dtype=np.int32)
    data = np.array(data, dtype=np.float32)
    return csr_matrix((data, (rows, cols)), shape=(1, B * V), dtype=np.float32)


def sparse_equal(a, b, tol=1e-6):
    """Check if two sparse matrices are approximately equal."""
    if a.shape != b.shape:
        return False

    # Convert to dense for easier comparison (small matrices in tests)
    a_dense = a.toarray()
    b_dense = b.toarray()

    return np.allclose(a_dense, b_dense, atol=tol)


def test_initialization():
    """Test that initialization produces correct result."""
    print("Test 1: Initialization")

    V = 100  # Smaller vocab for testing
    B = 5
    Tmax = 16
    max_after = 6

    # Test case: simple token sequence
    tokens = [10, 20, 30, 40, 50, 60]

    buf = AfterBuffer(V=V, B=B, Tmax=Tmax, max_after=max_after)
    buf.initialize(tokens)

    expected = compute_expected(tokens, V=V, B=B, Tmax=Tmax)

    if sparse_equal(buf.x, expected):
        print("  ✓ PASS: Initialization correct")
        return True
    else:
        print("  ✗ FAIL: Initialization incorrect")
        print(f"    Expected:\n{expected.toarray()}")
        print(f"    Got:\n{buf.x.toarray()}")
        return False


def test_single_update():
    """Test a single update operation."""
    print("\nTest 2: Single Update")

    V = 100
    B = 5
    Tmax = 16
    max_after = 6

    # Initial tokens
    initial = [10, 20, 30, 40, 50, 60]
    new_token = 70

    # Expected after update: remove 10, add 70
    expected_tokens = [20, 30, 40, 50, 60, 70]

    buf = AfterBuffer(V=V, B=B, Tmax=Tmax, max_after=max_after)
    buf.initialize(initial)
    buf.update(new_token)

    expected = compute_expected(expected_tokens, V=V, B=B, Tmax=Tmax)

    if sparse_equal(buf.x, expected):
        print("  ✓ PASS: Single update correct")
        return True
    else:
        print("  ✗ FAIL: Single update incorrect")
        print(f"    Expected tokens: {expected_tokens}")
        print(f"    Got tokens: {buf.tokens}")

        # Show differences
        diff = buf.x.toarray() - expected.toarray()
        nonzero = np.abs(diff) > 1e-6
        if np.any(nonzero):
            indices = np.where(nonzero)
            print(f"    Differences at indices: {indices}")
            print(f"    Expected values: {expected.toarray()[nonzero]}")
            print(f"    Got values: {buf.x.toarray()[nonzero]}")
        return False


def test_multiple_updates():
    """Test multiple consecutive updates."""
    print("\nTest 3: Multiple Updates")

    V = 100
    B = 5
    Tmax = 16
    max_after = 6

    # Initial tokens
    initial = [10, 20, 30, 40, 50, 60]
    new_tokens = [70, 80, 90, 95]

    buf = AfterBuffer(V=V, B=B, Tmax=Tmax, max_after=max_after)
    buf.initialize(initial)

    for token in new_tokens:
        buf.update(token)

    # Expected final state
    expected_tokens = [50, 60, 70, 80, 90, 95]
    expected = compute_expected(expected_tokens, V=V, B=B, Tmax=Tmax)

    if sparse_equal(buf.x, expected):
        print("  ✓ PASS: Multiple updates correct")
        return True
    else:
        print("  ✗ FAIL: Multiple updates incorrect")
        print(f"    Expected tokens: {expected_tokens}")
        print(f"    Got tokens: {buf.tokens}")
        return False


def test_repeated_tokens():
    """Test handling of repeated tokens in the window."""
    print("\nTest 4: Repeated Tokens")

    V = 100
    B = 5
    Tmax = 16
    max_after = 6

    # Tokens with repetition: 10 appears at positions 0 and 3
    initial = [10, 20, 10, 40, 50, 60]
    new_token = 70

    buf = AfterBuffer(V=V, B=B, Tmax=Tmax, max_after=max_after)
    buf.initialize(initial)
    buf.update(new_token)

    # After update: [20, 10, 40, 50, 60, 70]
    # Token 10 should now only appear at position 1 (was at position 3)
    expected_tokens = [20, 10, 40, 50, 60, 70]
    expected = compute_expected(expected_tokens, V=V, B=B, Tmax=Tmax)

    if sparse_equal(buf.x, expected):
        print("  ✓ PASS: Repeated tokens handled correctly")
        return True
    else:
        print("  ✗ FAIL: Repeated tokens handled incorrectly")
        print(f"    Expected tokens: {expected_tokens}")
        print(f"    Got tokens: {buf.tokens}")

        # Check specific token (10) values
        for bank in range(B):
            idx = bank * V + 10
            expected_val = expected[0, idx]
            got_val = buf.x[0, idx]
            if abs(expected_val - got_val) > 1e-6:
                print(f"    Bank {bank}, token 10: expected {expected_val:.6f}, got {got_val:.6f}")
        return False


def test_edge_case_all_same_token():
    """Test with all tokens being the same."""
    print("\nTest 5: All Same Token")

    V = 100
    B = 5
    Tmax = 16
    max_after = 6

    # All tokens are 42
    initial = [42, 42, 42, 42, 42, 42]

    buf = AfterBuffer(V=V, B=B, Tmax=Tmax, max_after=max_after)
    buf.initialize(initial)

    # Update with another 42
    buf.update(42)

    expected_tokens = [42, 42, 42, 42, 42, 42]
    expected = compute_expected(expected_tokens, V=V, B=B, Tmax=Tmax)

    if sparse_equal(buf.x, expected):
        print("  ✓ PASS: All same token correct")
        return True
    else:
        print("  ✗ FAIL: All same token incorrect")
        return False


def test_sliding_window_consistency():
    """Test that sliding window maintains consistency over many steps."""
    print("\nTest 6: Sliding Window Consistency")

    V = 100
    B = 5
    Tmax = 16
    max_after = 6

    # Simulate a sequence of tokens
    token_sequence = [i % 50 for i in range(20)]

    buf = AfterBuffer(V=V, B=B, Tmax=Tmax, max_after=max_after)
    buf.initialize(token_sequence[:max_after])

    # Slide through the sequence
    all_correct = True
    for i in range(max_after, len(token_sequence)):
        buf.update(token_sequence[i])

        # Check against expected
        expected_tokens = token_sequence[i - max_after + 1:i + 1]
        expected = compute_expected(expected_tokens, V=V, B=B, Tmax=Tmax)

        if not sparse_equal(buf.x, expected):
            print(f"  ✗ FAIL at step {i}")
            print(f"    Expected tokens: {expected_tokens}")
            print(f"    Got tokens: {buf.tokens}")

            # Show detailed comparison
            diff = buf.x.toarray() - expected.toarray()
            max_diff = np.abs(diff).max()
            print(f"    Max difference: {max_diff:.10f}")

            # Show some non-zero entries
            if buf.x.nnz > 0:
                print(f"    Buffer has {buf.x.nnz} non-zero entries")
                print(f"    Expected has {expected.nnz} non-zero entries")

                # Show first few entries from each
                buf_dense = buf.x.toarray()[0]
                exp_dense = expected.toarray()[0]
                nonzero_buf = np.where(buf_dense != 0)[0]
                nonzero_exp = np.where(exp_dense != 0)[0]

                if len(nonzero_buf) > 0:
                    print(f"    First few buffer indices: {nonzero_buf[:10]}")
                    print(f"    First few buffer values: {buf_dense[nonzero_buf[:10]]}")
                if len(nonzero_exp) > 0:
                    print(f"    First few expected indices: {nonzero_exp[:10]}")
                    print(f"    First few expected values: {exp_dense[nonzero_exp[:10]]}")

            all_correct = False
            break

    if all_correct:
        print("  ✓ PASS: Sliding window consistent over all steps")
        return True
    else:
        return False


def test_reset():
    """Test reset functionality."""
    print("\nTest 7: Reset")

    V = 100
    B = 5
    Tmax = 16
    max_after = 6

    buf = AfterBuffer(V=V, B=B, Tmax=Tmax, max_after=max_after)
    buf.initialize([10, 20, 30, 40, 50, 60])

    buf.reset()

    if len(buf.tokens) == 0 and buf.x.nnz == 0:
        print("  ✓ PASS: Reset works correctly")
        return True
    else:
        print("  ✗ FAIL: Reset did not clear state")
        return False


def main():
    print("=" * 50)
    print("Testing AfterBuffer Implementation")
    print("=" * 50)

    tests = [
        test_initialization,
        test_single_update,
        test_multiple_updates,
        test_repeated_tokens,
        test_edge_case_all_same_token,
        test_sliding_window_consistency,
        test_reset,
    ]

    results = []
    for test in tests:
        results.append(test())

    print("\n" + "=" * 50)
    print(f"Results: {sum(results)}/{len(results)} tests passed")
    if all(results):
        print("✓ All tests PASSED!")
    else:
        print("✗ Some tests FAILED")
    print("=" * 50)

    return all(results)


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
