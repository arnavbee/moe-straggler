"""
Unit tests for placement.py on synthetic marginals where the answer is known.

The load-bearing one is test_greedy_beats_contiguous_on_adversarial: if greedy
cannot beat contiguous placement on a marginal built so that contiguous is the
worst possible choice, then Figure 6 is measuring an artefact of the data rather
than a property of the algorithm.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import placement as P

E, N = 32, 8
CAP = E // N


def test_capacity_is_respected():
    rng = np.random.default_rng(3)
    for _ in range(50):
        counts = rng.random(E) * 1000
        dev = P.greedy_placement(counts, N)
        per_dev = np.bincount(dev, minlength=N)
        assert per_dev.tolist() == [CAP] * N, per_dev
        assert set(dev.tolist()) == set(range(N))
    print("PASS greedy puts exactly E/N experts on every device")


def test_uniform_marginal_is_perfectly_balanced():
    counts = np.ones(E) * 7.0
    for dev in (P.contiguous_placement(E, N), P.greedy_placement(counts, N)):
        s = P.straggler_marginal(counts, dev, N)
        assert abs(s - 1.0) < 1e-12, s
    print("PASS a uniform marginal gives S=1 under any placement")


def test_straggler_is_never_below_one():
    rng = np.random.default_rng(11)
    for _ in range(200):
        counts = rng.random(E) ** 3 * 1000
        for dev in (P.contiguous_placement(E, N), P.greedy_placement(counts, N)):
            s = P.straggler_marginal(counts, dev, N)
            assert s >= 1.0 - 1e-12, s
            assert s <= N + 1e-12, s
    print("PASS S stays in [1, N] -- max/mean cannot fall below the mean")


def test_greedy_beats_contiguous_on_adversarial():
    """
    Put the four heaviest experts on one contiguous block.  Contiguous
    placement then lands them all on device 0; greedy must spread them.
    """
    counts = np.ones(E)
    counts[:CAP] = 100.0                     # all the traffic in device 0's block
    s_contig = P.straggler_marginal(counts, P.contiguous_placement(E, N), N)
    s_greedy = P.straggler_marginal(counts, P.greedy_placement(counts, N), N)
    # No placement can beat the hottest single expert: whichever device holds it
    # carries at least its load, so N*max(counts)/total is the hard floor here.
    floor = N * counts.max() / counts.sum()
    assert s_contig > 7.0, s_contig           # device 0 holds all four hot experts
    assert s_greedy <= floor * 1.05, (s_greedy, floor)
    print("PASS greedy fixes an adversarial marginal that contiguous cannot "
          "(S %.2f -> %.2f, floor %.2f)" % (s_contig, s_greedy, floor))


def test_one_expert_cannot_be_spread():
    """
    A single hot expert is the floor no placement can beat: whichever device
    holds it carries the whole load, so S = N for every placement.
    """
    counts = np.zeros(E)
    counts[17] = 1.0
    for dev in (P.contiguous_placement(E, N), P.greedy_placement(counts, N)):
        assert abs(P.straggler_marginal(counts, dev, N) - N) < 1e-12
    print("PASS one hot expert pins S at N -- placement has no move left")


def test_oracle_is_at_least_as_good_as_heldout():
    """
    The oracle sees the traffic it is scored on, so on the same layer it can
    never be beaten by a placement fitted on anything else.  This is what makes
    S_oracle the floor the bar chart compares against.
    """
    rng = np.random.default_rng(5)
    L, K = 6, 8
    fit = rng.integers(0, E, size=(4000, L, K), dtype=np.int8)
    ev = rng.integers(0, E, size=(4000, L, K), dtype=np.int8)
    m_ev = P.layer_marginals(ev, E)
    m_fit = P.layer_marginals(fit, E)
    for l in range(L):
        s_oracle = P.straggler_marginal(m_ev[l], P.greedy_placement(m_ev[l], N), N)
        s_heldout = P.straggler_marginal(m_ev[l], P.greedy_placement(m_fit[l], N), N)
        assert s_oracle <= s_heldout + 1e-12, (l, s_oracle, s_heldout)
    print("PASS the in-sample oracle is never worse than the held-out fit")


def test_recovered_fraction_matches_its_definition():
    rng = np.random.default_rng(19)
    L, K = 4, 8
    fit = rng.integers(0, E, size=(3000, L, K), dtype=np.int8)
    ev = rng.integers(0, E, size=(3000, L, K), dtype=np.int8)
    r = P.evaluate_split(fit, ev, E, N)
    want = (r["S_contig"] - r["S_heldout"]) / (r["S_contig"] - 1.0)
    assert abs(r["recovered"] - want) < 1e-12
    assert r["S_contig"] >= 1.0 and r["S_heldout"] >= 1.0 and r["S_oracle"] >= 1.0
    print("PASS recovered = (S_contig - S_heldout) / (S_contig - 1)")


def test_non_divisible_device_count_raises():
    """
    E=32 into N=7 cannot give equal capacity.  Silently rounding would hand
    Figure 6 a placement that no real deployment could use.
    """
    for fn, args in ((P.contiguous_placement, (E, 7)),
                     (P.greedy_placement, (np.ones(E), 7))):
        try:
            fn(*args)
        except ValueError:
            continue
        raise AssertionError("%s accepted N=7 for E=32" % fn.__name__)
    print("PASS an indivisible N is refused instead of rounded")


if __name__ == "__main__":
    test_capacity_is_respected()
    test_uniform_marginal_is_perfectly_balanced()
    test_straggler_is_never_below_one()
    test_greedy_beats_contiguous_on_adversarial()
    test_one_expert_cannot_be_spread()
    test_oracle_is_at_least_as_good_as_heldout()
    test_recovered_fraction_matches_its_definition()
    test_non_divisible_device_count_raises()
    print("\nALL TESTS PASS")
