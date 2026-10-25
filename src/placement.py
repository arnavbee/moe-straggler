"""
Expert-to-device placement, the B->infinity limit of the straggler factor.

Figure 6 is the one that carries the claim "the straggler is a placement
problem, not a batching problem", and it reads out/placement.json -- but
nothing in the pipeline wrote that file, so a fresh clone could not rebuild it
and `python3 src/figures.py` died on fig6.  This is the missing step.

Everything here is the B->infinity limit: use the corpus-level expert marginal
instead of per-micro-batch counts, so the sampling noise that figures 2-5 are
about is gone by construction and what is left is pure popularity + placement.

    S = N * max_j P_j        P_j = share of (token, expert) assignments on dev j

Three placements per split, per layer, then averaged over the 24 layers:

  S_contig   experts [j*E/N, (j+1)*E/N) on device j.  What the sweep assumes.
  S_oracle   greedy fitted on the EVAL traffic itself.  Cheating, and the floor
             a perfect placement could reach.
  S_heldout  greedy fitted on the FIT traffic, scored on the EVAL traffic.  The
             only honest number: you must choose a placement before you see the
             requests.

  recovered  (S_contig - S_heldout) / (S_contig - 1), the fraction of the
             contiguous excess that a placement chosen in advance removes.

Greedy is largest-expert-first into the least-loaded device that still has room,
E/N experts per device.  Ties break to the lowest device index, which is why the
output is deterministic.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "out")

DOMAINS = ["code", "prose", "math", "chat"]
N = 8
SEED = 0          # only the random-half split uses it


def load_traces():
    tr = {}
    for d in DOMAINS:
        p = os.path.join(DATA, "trace_%s.npz" % d)
        if not os.path.exists(p):
            sys.exit("missing %s -- run collect.py first" % p)
        tr[d] = np.load(p)["topk"]              # (T, L, K) int8
    return tr


def layer_marginals(arr, n_experts):
    """(T, L, K) trace -> (L, E) float counts of (token, expert) assignments."""
    L = arr.shape[1]
    m = np.zeros((L, n_experts))
    for l in range(L):
        m[l] = np.bincount(arr[:, l, :].ravel().astype(np.int64),
                           minlength=n_experts)
    return m


def contiguous_placement(n_experts, n_dev):
    """expert -> device, the placement every other script in this repo assumes."""
    if n_experts % n_dev:
        raise ValueError("E=%d not divisible by N=%d" % (n_experts, n_dev))
    return np.arange(n_experts) // (n_experts // n_dev)


def greedy_placement(counts, n_dev):
    """
    Largest-expert-first bin packing into n_dev devices of equal expert capacity.

    counts : (E,) load per expert, from whichever traffic the placement is
             allowed to see.  Returns expert -> device.
    """
    counts = np.asarray(counts, dtype=float)
    E = counts.shape[0]
    if E % n_dev:
        raise ValueError("E=%d not divisible by N=%d" % (E, n_dev))
    cap = E // n_dev
    load = np.zeros(n_dev)
    taken = np.zeros(n_dev, dtype=np.int64)
    dev = np.empty(E, dtype=np.int64)
    for e in np.argsort(-counts, kind="stable"):
        free = np.where(taken < cap)[0]
        j = free[np.argmin(load[free])]         # lowest index among the least loaded
        dev[e] = j
        load[j] += counts[e]
        taken[j] += 1
    return dev


def straggler_marginal(counts, dev, n_dev):
    """S = N * max_j P_j in the B->infinity limit.  1.0 means perfectly balanced."""
    loads = np.bincount(dev, weights=counts, minlength=n_dev)
    total = counts.sum()
    if total <= 0:
        raise ValueError("empty traffic: no assignments to place")
    return n_dev * loads.max() / total


def evaluate_split(fit, ev, n_experts, n_dev=N):
    """One (fit traffic, eval traffic) pair -> the three S values and recovered."""
    m_fit = layer_marginals(fit, n_experts)
    m_ev = layer_marginals(ev, n_experts)
    contig = contiguous_placement(n_experts, n_dev)
    s_c, s_o, s_h = [], [], []
    for l in range(m_ev.shape[0]):
        s_c.append(straggler_marginal(m_ev[l], contig, n_dev))
        s_o.append(straggler_marginal(m_ev[l], greedy_placement(m_ev[l], n_dev), n_dev))
        s_h.append(straggler_marginal(m_ev[l], greedy_placement(m_fit[l], n_dev), n_dev))
    S_contig = float(np.mean(s_c))
    S_oracle = float(np.mean(s_o))
    S_heldout = float(np.mean(s_h))
    return {
        "S_contig": S_contig,
        "S_oracle": S_oracle,
        "S_heldout": S_heldout,
        "recovered": (S_contig - S_heldout) / (S_contig - 1.0),
    }


def build_splits(tr, rng):
    """
    Five fit/eval pairs, ordered easiest to hardest generalisation.

    The first is the optimistic case -- the placement is fitted on a random half
    of the same mixed traffic it is scored on -- and the two single-domain
    transfers are the pessimistic one.
    """
    allarr = np.concatenate([tr[d] for d in DOMAINS], axis=0)
    perm = rng.permutation(allarr.shape[0])
    half = len(perm) // 2
    math = tr["math"]
    mhalf = math.shape[0] // 2
    return [
        ("random half -> other half (mixed traffic)",
         allarr[perm[:half]], allarr[perm[half:]]),
        ("code+prose -> math+chat (unseen domains)",
         np.concatenate([tr["code"], tr["prose"]], axis=0),
         np.concatenate([tr["math"], tr["chat"]], axis=0)),
        ("code -> math", tr["code"], tr["math"]),
        ("chat -> code", tr["chat"], tr["code"]),
        ("math -> math (same domain, 1st half->2nd)", math[:mhalf], math[mhalf:]),
    ]


def main():
    os.makedirs(OUT, exist_ok=True)
    tr = load_traces()
    E = int(max(a.max() for a in tr.values())) + 1
    print("E=%d  N=%d  layers=%d" % (E, N, next(iter(tr.values())).shape[1]))

    rng = np.random.default_rng(SEED)
    out = {}
    print("%-44s %8s %8s %8s %9s" % ("split", "contig", "heldout", "oracle", "recov"))
    for name, fit, ev in build_splits(tr, rng):
        r = evaluate_split(fit, ev, E)
        out[name] = r
        print("%-44s %8.4f %8.4f %8.4f %8.1f%%"
              % (name, r["S_contig"], r["S_heldout"], r["S_oracle"],
                 100 * r["recovered"]))

    path = os.path.join(OUT, "placement.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote %s" % path)


if __name__ == "__main__":
    main()
