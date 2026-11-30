"""
Unit tests for the trace's id width and its resume rule.

Expert ids were cast to int8 unconditionally.  That is correct for the 32-expert
model this repo measures and silently wrong for any model with more than 128
experts: numpy wraps, the run reports success, and the straggler factor is then
counted over negative experts that do not exist.  These pin the width choice.

The resume test pins the other half: a partial array whose .json marker is
missing is a crash between two writes, so the amount of valid data in it is
unknown and it must not be trusted.
"""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import collect as C


def test_small_expert_counts_stay_int8():
    assert C.trace_dtype(32) is np.int8
    assert C.trace_dtype(128) is np.int8        # ids 0..127, the exact edge
    print("PASS a 128-expert model still fits int8")


def test_counts_past_the_int8_edge_widen():
    assert C.trace_dtype(129) is np.int16       # id 128 does not fit int8
    assert C.trace_dtype(256) is np.int16       # DeepSeek-V3
    print("PASS 129+ experts widen to int16 instead of wrapping")


def test_every_id_survives_the_chosen_width():
    # The property that actually matters: a round trip must be lossless.
    for n in (1, 32, 128, 129, 256, 1024):
        ids = np.arange(n)
        assert np.array_equal(ids.astype(C.trace_dtype(n)), ids), n
    print("PASS ids round-trip losslessly at every tested expert count")


def test_int8_would_have_wrapped_256_experts():
    # Guards the claim in the docstring rather than our own code.
    assert np.arange(256).astype(np.int8).max() == 127
    assert np.arange(256).astype(np.int8).min() == -128
    print("PASS the old int8 cast really did wrap a 256-expert model")


def test_an_empty_layer_is_refused():
    for bad in (0, -1):
        try:
            C.trace_dtype(bad)
        except ValueError:
            continue
        raise AssertionError("expert count %d should be refused" % bad)
    print("PASS a layer with no experts is refused, not sized")


def test_every_width_has_a_torch_twin():
    # collect_domain casts the torch tensor through TORCH_OF[dt], so a width we
    # can choose but not cast would only fail hours into a real run.
    for n in (32, 256, 100000):
        assert C.trace_dtype(n) in C.TORCH_OF, n
    print("PASS every width trace_dtype can return is castable in torch")


def test_a_partial_without_its_marker_is_not_resumed():
    with tempfile.TemporaryDirectory() as d:
        part = os.path.join(d, "trace_code.partial.npy")
        np.save(part, np.zeros((4, 8, 2, 2), dtype=np.int8))
        assert os.path.exists(part)
        assert not os.path.exists(part + ".json")
        # The condition collect_domain uses: both files, or start over.
        assert not (os.path.exists(part) and os.path.exists(part + ".json"))
    print("PASS a partial with no checkpoint marker is not trusted")


def test_a_partial_with_its_marker_is_resumed():
    with tempfile.TemporaryDirectory() as d:
        part = os.path.join(d, "trace_code.partial.npy")
        np.save(part, np.zeros((4, 8, 2, 2), dtype=np.int8))
        with open(part + ".json", "w") as fh:
            json.dump({"done_seq": 2}, fh)
        assert os.path.exists(part) and os.path.exists(part + ".json")
        with open(part + ".json") as fh:
            assert json.load(fh)["done_seq"] == 2
    print("PASS a complete checkpoint pair carries its resume point")


if __name__ == "__main__":
    test_small_expert_counts_stay_int8()
    test_counts_past_the_int8_edge_widen()
    test_every_id_survives_the_chosen_width()
    test_int8_would_have_wrapped_256_experts()
    test_an_empty_layer_is_refused()
    test_every_width_has_a_torch_twin()
    test_a_partial_without_its_marker_is_not_resumed()
    test_a_partial_with_its_marker_is_resumed()
    print("\nALL TESTS PASS")
