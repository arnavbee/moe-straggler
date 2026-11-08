"""
Unit tests for the sweep's setup: how many experts there are, and which device
counts that number actually supports.

Both were implicit before.  E came from the largest expert id the trace happened
to contain, and NS was trusted, so a model whose expert count does not divide
some N in NS crashed inside a numpy reshape after the counting for that
(layer, B) had already been paid for.  These pin the refusals.
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sweep as S


def _trace(path, n_experts, T=64, L=2, K=2):
    """An on-disk trace that routes to all n_experts experts."""
    hi = n_experts - 1
    ids = np.arange(hi + 1)
    flat = np.resize(ids, T * L * K).astype(np.int8)
    kw = {"topk": flat.reshape(T, L, K),
          "seq_id": np.zeros(T, dtype=np.int32),
          "pos": np.arange(T, dtype=np.int16)}
    kw["n_experts"] = np.int32(n_experts)
    np.savez_compressed(path, **kw)


def test_stored_count_wins_over_the_largest_id():
    # 32 experts in the config, but expert 31 is never routed to.
    tr = {"code": _mk(max_id=30)}
    assert S.resolve_n_experts(tr, 32) == 32
    print("PASS a dead top expert does not shrink E")


def test_inferred_count_is_used_when_nothing_was_stored():
    tr = {"code": _mk(max_id=31)}
    assert S.resolve_n_experts(tr, None) == 32
    print("PASS E falls back to the largest routed id when the trace has no count")


def test_an_id_above_the_stored_count_is_refused():
    tr = {"code": _mk(max_id=40)}
    try:
        S.resolve_n_experts(tr, 32)
    except SystemExit as e:
        assert "40" in str(e) and "32" in str(e), e
        print("PASS an id past the recorded expert count exits")
        return
    raise AssertionError("an out-of-range expert id was accepted")


def test_indivisible_device_counts_are_dropped_not_reshaped():
    # 24 experts: 2, 4, 8 divide it; 16 and 32 do not.
    assert S.usable_device_counts(24, [2, 4, 8, 16, 32]) == [2, 4, 8]
    # 8 experts cannot be spread over 16 devices at all.
    assert S.usable_device_counts(8, [2, 4, 8, 16, 32]) == [2, 4, 8]
    print("PASS an N that does not divide E is skipped")


def test_no_usable_device_count_exits():
    try:
        S.usable_device_counts(7, [2, 4, 8])
    except SystemExit as e:
        assert "7" in str(e), e
        print("PASS a prime expert count with no usable N exits")
        return
    raise AssertionError("a sweep with no usable device count was allowed")


def test_n_of_one_is_not_a_straggler_measurement():
    # S = N * max_j P_j is identically 1 at N=1, so it carries no information.
    assert 1 not in S.usable_device_counts(32, [1, 2, 4])
    print("PASS N=1 is excluded")


def test_traces_from_different_models_are_not_pooled():
    with tempfile.TemporaryDirectory() as d:
        for dom, e in zip(S.DOMAINS, [32, 32, 64, 32]):
            _trace(os.path.join(d, "trace_%s.npz" % dom), e)
        old = S.DATA
        S.DATA = d
        try:
            S.load_traces()
        except SystemExit as e:
            assert "32" in str(e) and "64" in str(e), e
            print("PASS traces that disagree on the expert count are refused")
            return
        finally:
            S.DATA = old
    raise AssertionError("two different models were pooled into 'all'")


def test_matching_traces_load_and_pool():
    with tempfile.TemporaryDirectory() as d:
        for dom in S.DOMAINS:
            _trace(os.path.join(d, "trace_%s.npz" % dom), 32)
        old = S.DATA
        S.DATA = d
        try:
            tr, stored = S.load_traces()
        finally:
            S.DATA = old
    assert stored == 32, stored
    assert set(tr) == set(S.DOMAINS) | {"all"}, sorted(tr)
    assert tr["all"].shape[0] == sum(tr[d].shape[0] for d in S.DOMAINS)
    print("PASS four matching traces load and pool into 'all'")


def _mk(max_id):
    """An in-memory (T, L, K) array covering ids [0, max_id]."""
    ids = np.arange(max_id + 1)
    return np.resize(ids, 64 * 2 * 2).reshape(64, 2, 2).astype(np.int16)


if __name__ == "__main__":
    test_stored_count_wins_over_the_largest_id()
    test_inferred_count_is_used_when_nothing_was_stored()
    test_an_id_above_the_stored_count_is_refused()
    test_indivisible_device_counts_are_dropped_not_reshaped()
    test_no_usable_device_count_exits()
    test_n_of_one_is_not_a_straggler_measurement()
    test_traces_from_different_models_are_not_pooled()
    test_matching_traces_load_and_pool()
    print("\nALL TESTS PASS")
