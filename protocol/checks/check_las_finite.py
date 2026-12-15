"""Exactness of the LAS adapter on the finite source of the length rule, on a real model.

With a short length T the law of the final text under ordinary sampling (top-k, special tokens masked, end at the
first length >= T with valid UTF-8, at most T + extra tokens) can be enumerated exactly.  We send N texts through
the adapter, each with its own key and stream, and compare the counts of the texts with that law by a Pearson
chi-square test (texts with expected count below 5 pooled).  Run with --adapter for any adapter module, e.g. the
version before the per-history length rule, to see that the test detects a boundary bias.

    python -I checks/check_las_finite.py --model-dir M --prompt "..." --T 2 --k 64 --n 3000 [--adapter las_adapter]
"""
from __future__ import annotations

import argparse
import collections
import importlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import c4proto as C  # noqa: E402


def dead(b: bytes) -> bool:
    import codecs
    try:
        codecs.getincrementaldecoder("utf-8")().decode(b, final=False)
        return False
    except UnicodeDecodeError:
        return True


def exact_text_law(env, prompt_ids, k, T, extra):
    """{text bytes: probability} of ordinary sampling under the length rule; failures under key None."""
    law = collections.defaultdict(float)
    n0 = len(prompt_ids)
    calls = 0

    def rec(ids, mass):
        nonlocal calls
        gen = ids[n0:]
        out = b"".join(env.table[t] for t in gen)
        if len(gen) >= T and C.utf8_ok(out):
            law[out] += mass
            return
        if len(gen) >= T + extra or dead(out):      # a text that can no longer become valid UTF-8 fails
            law[None] += mass
            return
        st = env.stepper(ids[:n0])            # the senders' schedule: prompt prefill, then one token at a time
        for t in gen:
            st.append(t)
        calls += 1
        p = env.law(st)
        tid, vals, _ = C.topk(p, k)
        vals = vals.double() / vals.double().sum()
        for t, v in zip(tid.tolist(), vals.tolist()):
            if v > 0:
                rec(ids + [int(t)], mass * v)

    rec(list(prompt_ids), 1.0)
    return dict(law), calls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--T", type=int, default=2)
    ap.add_argument("--extra", type=int, default=8)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--adapter", default="las_adapter")
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    from scipy.stats import chi2

    env = C.Env(args.model_dir, proj="auto")
    A = importlib.import_module(args.adapter)
    prompt_ids = env.tok(args.prompt)["input_ids"]
    t0 = time.time()
    law, calls = exact_text_law(env, prompt_ids, args.k, args.T, args.extra)
    print(f"exact law: {len(law)} texts from {calls} forward calls, mass {sum(law.values()):.12f}", flush=True)
    counts = collections.Counter()
    pending_end = 0
    for s in range(args.n):
        stream = C.message_bits(args.seed, s, 64 * args.T)
        key = C.sample_key("las-finite-check", s)
        rec, text, _ = A.send_stream(env, args.k, args.prompt, stream, key, args.T, extra=args.extra)
        if not rec["complete"]:
            counts[None] += 1
        else:
            counts[text.encode("utf-8")] += 1
        pending_end += rec.get("retained_final", 0) > 0
    unknown = [t for t in counts if t not in law]
    O, E, rest_o, rest_e = [], [], 0.0, 0.0
    for t, pr in sorted(law.items(), key=lambda x: -x[1]):
        e = pr * args.n
        if e >= 5:
            O.append(counts.get(t, 0))
            E.append(e)
        else:
            rest_o += counts.get(t, 0)
            rest_e += e
    rest_o += sum(counts[t] for t in unknown)
    if rest_e >= 5 or not E:
        O.append(rest_o)
        E.append(rest_e)
    else:
        O[-1] += rest_o
        E[-1] += rest_e
    stat = sum((o - e) ** 2 / e for o, e in zip(O, E))
    df = len(O) - 1
    p = 0.0 if unknown else float(chi2.sf(stat, df))
    res = dict(adapter=args.adapter, model=os.path.basename(args.model_dir.rstrip("/")), prompt=args.prompt,
               T=args.T, k=args.k, n=args.n, texts_exact=len(law), bins=len(O), chi2=stat, df=df, p=p,
               texts_outside_law=len(unknown), runs_with_pending_at_end=pending_end,
               seconds=round(time.time() - t0, 1))
    print(json.dumps(res), flush=True)
    if args.out:
        with open(args.out, "a") as fh:
            fh.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
