"""
Run the full offline sweep over the collected traces and write a tidy CSV.

Axes: domain x layer x micro-batch size B x device count N.
Cost control: expert counts are computed once per (layer, B, ordering) and the
device pooling for every N is then just a reshape of the same count matrix.
"""
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as A

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "out")

BS = [128, 256, 512, 1024, 2048, 4096, 8192, 16384]
NS = [2, 4, 8, 16, 32]
N_SHUFFLES = 20
DOMAINS = ["code", "prose", "math", "chat"]


def load_traces():
    """Returns (traces, n_experts) where n_experts is the count collect.py stored,
    or None when every trace predates that field."""
    tr = {}
    stored = set()
    for d in DOMAINS:
        p = os.path.join(DATA, "trace_%s.npz" % d)
        if not os.path.exists(p):
            print("missing %s" % p, file=sys.stderr)
            continue
        z = np.load(p)
        tr[d] = z["topk"]                      # (T, L, K) int8
        if "n_experts" in z.files:
            stored.add(int(z["n_experts"]))
    if len(stored) > 1:
        sys.exit("traces disagree on the expert count: %s -- they are not the "
                 "same model, so pooling them into 'all' is meaningless"
                 % sorted(stored))
    if len(tr) == len(DOMAINS):
        tr["all"] = np.concatenate([tr[d] for d in DOMAINS], axis=0)
    return tr, (stored.pop() if stored else None)


def resolve_n_experts(tr, stored):
    """The expert count to group onto devices.

    Prefer what collect.py recorded from the model config.  Falling back to
    1 + the largest id in the trace is only correct if every expert was routed
    to at least once: one expert the run never hit makes E too small, which
    silently shifts which experts share a device and renormalises p_marg over
    the wrong total.  So say so when that is the number being used.
    """
    seen = int(max(a.max() for a in tr.values())) + 1
    if stored is None:
        print("warning: traces carry no n_experts; inferring E=%d from the "
              "largest routed id. Re-run collect.py to record the real count."
              % seen, file=sys.stderr)
        return seen
    if seen > stored:
        sys.exit("trace holds expert id %d but collect.py recorded only %d "
                 "experts" % (seen - 1, stored))
    if seen < stored:
        print("note: %d of %d experts were never routed to"
              % (stored - seen, stored), file=sys.stderr)
    return stored


def usable_device_counts(E, ns):
    """Contiguous placement needs E/N experts per device, so drop any N that does
    not divide E rather than letting the reshape blow up after the counting."""
    ok = [n for n in ns if n >= 2 and E % n == 0]
    for n in ns:
        if n in ok:
            continue
        why = ("S = N * max_j P_j is identically 1 there" if n < 2
               else "%d experts do not split evenly onto it" % E)
        print("skipping N=%d: %s" % (n, why), file=sys.stderr)
    if not ok:
        sys.exit("no device count in %s divides E=%d" % (ns, E))
    return ok


def main():
    os.makedirs(OUT, exist_ok=True)
    tr, stored = load_traces()
    if not tr:
        sys.exit("no traces found -- run collect.py first")
    any_d = next(iter(tr.values()))
    T0, L, K = any_d.shape
    E = resolve_n_experts(tr, stored)
    ns = usable_device_counts(E, NS)
    print("L=%d K=%d E=%d  N=%s  domains=%s" % (L, K, E, ns, list(tr)))

    rows = []
    rng = np.random.default_rng(20260914)
    t0 = time.time()
    for dom, arr in tr.items():
        T = arr.shape[0]
        arr = arr.astype(np.int16)             # int8 would overflow the +offset trick
        # top-1 repetition rate, Mixtral's statistic, per layer
        rep = [A.adjacent_repeat_rate(arr[:, l, :]) for l in range(L)]
        perms = [rng.permutation(T) for _ in range(N_SHUFFLES)]
        for l in range(L):
            tl = arr[:, l, :]
            tot = np.bincount(tl.ravel().astype(np.int64), minlength=E)
            p_marg = tot / tot.sum()
            for B in BS:
                if T // B < 4:
                    continue
                c_obs = A.expert_counts(tl, B, None, E)
                c_shuf = [A.expert_counts(tl, B, pm, E) for pm in perms]
                for N in ns:
                    P = p_marg.reshape(N, E // N).sum(axis=1)
                    s_o = A.straggler(c_obs, N)
                    s_s = np.concatenate([A.straggler(c, N) for c in c_shuf])
                    rows.append({
                        "domain": dom, "layer": l, "B": B, "N": N,
                        "n_micro": int(c_obs.shape[0]),
                        "S_obs_mean": s_o.mean(), "S_obs_p5": np.percentile(s_o, 5),
                        "S_obs_p50": np.percentile(s_o, 50),
                        "S_obs_p95": np.percentile(s_o, 95), "S_obs_max": s_o.max(),
                        "S_shuf_mean": s_s.mean(), "S_shuf_p5": np.percentile(s_s, 5),
                        "S_shuf_p95": np.percentile(s_s, 95),
                        "S_iid": A.s_iid(B, K, N, P, E=E),
                        "S_iid_asym": A.s_iid_asymptotic(B, K, N),
                        "N_maxP": N * p_marg.reshape(N, E // N).sum(axis=1).max(),
                        "M_obs_mean": A.expert_max_ratio(c_obs).mean(),
                        "H_obs_mean": A.entropy_norm(c_obs).mean(),
                        "G_obs_mean": A.gini(c_obs).mean(),
                        "dead_obs_mean": A.dead_experts(c_obs).mean(),
                        "rep_top1": rep[l],
                    })
        print("%-6s done  %5.1f s" % (dom, time.time() - t0), flush=True)

    if not rows:
        sys.exit("no rows: every micro-batch size in %s needs at least 4 "
                 "micro-batches, and the longest trace is %d tokens"
                 % (BS, max(a.shape[0] for a in tr.values())))

    csv_path = os.path.join(OUT, "sweep.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v)
                        for k, v in r.items()})
    print("wrote %s (%d rows)" % (csv_path, len(rows)))

    # per-domain, per-layer expert marginals, for Figure 1
    marg = {}
    for dom, arr in tr.items():
        if dom == "all":
            continue
        a = arr.astype(np.int16)
        m = np.zeros((a.shape[1], E))
        for l in range(a.shape[1]):
            c = np.bincount(a[:, l, :].ravel().astype(np.int64), minlength=E)
            m[l] = c / c.sum()
        marg[dom] = m.tolist()
    json.dump({"E": E, "K": K, "L": L, "marginals": marg},
              open(os.path.join(OUT, "marginals.json"), "w"))
    print("wrote marginals.json")


if __name__ == "__main__":
    main()
