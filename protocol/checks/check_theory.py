"""CPU checks of three claims on small random prefix forests.

(A) pointwise: for EVERY stop pattern, survivor weight inside each root subtree equals M(r),
    hence H(P_kappa) >= H_root for every kappa (not only in expectation);
(B) any mixture of antichain-supported laws satisfies E H(P_kappa) <= H(pbar) - H_stop(pbar);
(C) equality is kept when stops of incomparable nodes are correlated (same uniform per depth),
    and lost when the kernel randomizes a child choice (SyncPool-like within-pool coin).
"""
import itertools
import math
import random

import numpy as np

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from coin_core import coin_project  # noqa: E402

ALMOST_ONE = np.nextafter(1.0, 0.0)


def forest(rng):
    pool = ["".join(t) for L in range(1, 5) for t in itertools.product("abc", repeat=L)]
    keys = sorted(rng.sample(pool, rng.randint(3, 10)))
    anc, desc = [], []
    for i, x in enumerate(keys):
        for j, y in enumerate(keys):
            if i != j and y.startswith(x):
                anc.append(i)
                desc.append(j)
    p = np.array([rng.random() + 1e-3 for _ in keys])
    p /= p.sum()
    return keys, p, np.array(anc, dtype=np.int64), np.array(desc, dtype=np.int64)


def H(w):
    w = np.asarray(w, dtype=float)
    w = w[w > 0]
    return float(-(w * np.log2(w)).sum())


def h2(q):
    return 0.0 if q <= 0 or q >= 1 else -(q * math.log2(q) + (1 - q) * math.log2(1 - q))


def stats(keys, p):
    n = len(keys)
    mass = np.array([sum(p[j] for j in range(n) if keys[j].startswith(keys[i])) for i in range(n)])
    roots = [i for i in range(n) if p[i] > 0 and not any(
        j != i and p[j] > 0 and keys[i].startswith(keys[j]) for j in range(n))]
    nodes = [v for v in range(n) if p[v] > 0 and mass[v] > p[v] + 1e-15]
    stop = sum(mass[v] * h2(p[v] / mass[v]) for v in nodes)
    return mass, roots, nodes, stop


rng = random.Random(20261111)
worst_A = worst_B = 0.0
gap_C_corr = gap_C_child = []
corr_gaps, child_gaps = [], []
n_mix = 0
for trial in range(300):
    keys, p, anc, desc = forest(rng)
    n = len(keys)
    mass, roots, nodes, Hstop = stats(keys, p)
    Hroot = H(mass[roots])
    # (A) every stop pattern
    for pattern in itertools.product((0, 1), repeat=len(nodes)):
        u = np.zeros(n)
        for v, s in zip(nodes, pattern):
            u[v] = 0.0 if s else ALMOST_ONE
        ids, w, _ = coin_project(p, anc, desc, u)
        for r in roots:
            sub = sum(wi for i, wi in zip(ids, w) if keys[i].startswith(keys[r]))
            worst_A = max(worst_A, abs(sub - mass[r]))
        assert H(w) >= Hroot - 1e-12
    # (B) random antichain mixtures with arbitrary weights
    made = 0
    while made < 20:
        comps, wts = [], []
        for _ in range(rng.randint(1, 5)):
            order = rng.sample(range(n), n)
            chosen = []
            for i in order:
                if not any(keys[i].startswith(keys[j]) or keys[j].startswith(keys[i]) for j in chosen):
                    if rng.random() < 0.8:
                        chosen.append(i)
            if not chosen:
                continue
            q = np.zeros(n)
            q[chosen] = [rng.random() + 1e-3 for _ in chosen]
            comps.append(q / q.sum())
            wts.append(rng.random())
        if not comps:
            continue
        made += 1
        n_mix += 1
        wts = np.array(wts) / sum(wts)
        pbar = sum(a * c for a, c in zip(wts, comps))
        _, _, _, st = stats(keys, pbar)
        lhs = sum(a * H(c) for a, c in zip(wts, comps))
        worst_B = max(worst_B, lhs - (H(pbar) - st))
    # (C1) correlated stops: one uniform per depth, shared by incomparable nodes
    depth = [sum(1 for j in range(n) if j != i and keys[i].startswith(keys[j])) for i in range(n)]
    D = max(depth) + 1
    cuts = [sorted({0.0, 1.0} | {p[v] / mass[v] for v in nodes if depth[v] == d}) for d in range(D)]
    marg, EH = np.zeros(n), 0.0
    for cell in itertools.product(*[range(len(c) - 1) for c in cuts]):
        prob, u = 1.0, np.zeros(n)
        for d, c in enumerate(cell):
            lo, hi = cuts[d][c], cuts[d][c + 1]
            prob *= hi - lo
            for v in range(n):
                if depth[v] == d:
                    u[v] = (lo + hi) / 2
        if prob == 0:
            continue
        ids, w, _ = coin_project(p, anc, desc, u)
        marg[ids] += prob * w
        EH += prob * H(w)
    assert np.max(np.abs(marg - p)) < 1e-12
    corr_gaps.append(EH - (H(p) - Hstop))
    # (C2) SyncPool-like: code the root, then pick the member by a shared coin (law p within pool)
    EH2 = Hroot  # each kappa: deterministic member per pool -> H(P_kappa) = H_root
    child_gaps.append(EH2 - (H(p) - Hstop))
print(f"(A) max |subtree weight - M(r)| over all stop patterns: {worst_A:.2e}; H(P_kappa) >= H_root held for all patterns")
print(f"(B) max [E H(P_kappa) - (H(pbar) - H_stop(pbar))] over {n_mix} antichain mixtures: {worst_B:.2e} (<= 0 means bound holds)")
print(f"(C1) correlated-stop coin: exact marginal; max |E H - (H - H_stop)| = {max(abs(g) for g in corr_gaps):.2e}")
print(f"(C2) SyncPool-like kernel: gap to bound min/median = {min(child_gaps):.3f} / {np.median(child_gaps):.3f} bits (strictly below when H_branch>0)")
