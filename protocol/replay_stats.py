"""Replay of Native's texts (ordinary top-k sampling, the texts of the main table) for the appendix statistics.

For every Native case of an E1 file (prompt + token_ids), one teacher-forced forward pass over prompt + text gives
the logits of every step; the per-step statistics run on CPU workers.  Per step t (1-based) of a case with k:

  p_t        float64 softmax of the masked logits (as Env.law), pr_t the k-truncated string law (C._rep_law)
  H_key, H_root, H_branch, H_stop     the decomposition of e0_atlas.decompose
  corr       finite-text correction of App. A:  sum over nodes v of M(v) * min(h2(q_v), h2(lambda_v)),
             lambda_v = P(the walk ends at a strict descendant w of v that lies more than (T - t - 3)/2 bytes
             beyond v, or after which the text can no longer become valid UTF-8 | it reaches v)
  span       largest minus smallest unmasked logit (nats, temperature 1), for App. precision
  unlock     per bin of logit(q_v) (200 uniform bins on [-25, 25] plus two overflow bins):
             sum of M(v) and sum of M(v) h2(q_v); h2 is symmetric in logit(q), so sorting the paired bins by
             |logit q| gives the curve "nodes reached per step vs. H_stop recovered" exactly at the bin edges
  top_stop   per string, its summed contribution M(v) h2(q_v) to H_stop (top 200 kept per cell)

The forward pass is one batched pass, not the sender's incremental KV-cache pass, so the logits agree with the
sender's to bf16 rounding; every statistic here is an average over steps and does not depend on the last bit.

Output (jsonl): one "case" line per text, one "cell" line per (k) once all its cases are done; resumable.

Usage:
  python -I -u replay_stats.py --tag llama31_8b --model-dir .../Meta-Llama-3.1-8B \
      --in runs_8b/e1_llama31_8b.jsonl --out runs_8b/replay_llama31_8b.jsonl [--workers 8] [--max-sample 100]
"""
from __future__ import annotations

import argparse
import collections
import json
import multiprocessing as mp
import os
import sys
import time

_STEPWISE_SRC = os.environ.get("STEPWISE_SRC")
if _STEPWISE_SRC:
    sys.path.insert(0, _STEPWISE_SRC)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

EDGES = np.linspace(-25.0, 25.0, 201)          # 200 bins of width 0.25 in logit(q); index 0 / 201 overflow
NB = EDGES.size + 1
TOPN = 200


# ---------------------------------------------------------------------------
# worker side: tokenizer-only environment (no model), built once per worker
# ---------------------------------------------------------------------------

_E = None


def _light_env(model_dir: str, V: int, proj: str):
    import torch
    from transformers import AutoTokenizer

    import c4proto as C
    from coin_core import CoinIndex

    class LightEnv(C.Env):
        def __init__(self):            # Env.__init__ without the model: the static prefix structure only
            self.tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
            self.tok.clean_up_tokenization_spaces = False
            self.V = V
            self.table, self.tok_kind = C.token_bytes_table(self.tok, V)
            self.mask_np = np.array([bool(b) for b in self.table])
            self.index = CoinIndex(self.table)
            self.proj = proj
            self.temperature, self.top_p = 1.0, 1.0
            self.klen = np.array([len(b) for b in self.table], dtype=np.int64)
            self.rep_of = self.index.rep_of
            self.anc, self.desc = self.index.anc, self.index.desc
            self.max_key_len = self.index.max_key_len
            o = np.lexsort((-self.klen[self.anc], self.desc))
            self.anc_short, self.desc_short = self.anc[o], self.desc[o]
            o = np.lexsort((self.klen[self.anc], self.desc))
            self.anc_long, self.desc_long = self.anc[o], self.desc[o]

    torch.set_num_threads(1)
    return LightEnv()


def _init(model_dir, V, proj):
    global _E
    _E = _light_env(model_dir, V, proj)


def _h2(q):
    q = np.clip(q, 0.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -(q * np.log2(q) + (1 - q) * np.log2(1 - q))
    return np.nan_to_num(h)


_DEAD = {}


def _dead(pend: bytes) -> np.ndarray:
    """Per token: True if no continuation makes (pending bytes of the current character) + token valid UTF-8."""
    m = _DEAD.get(pend)
    if m is None:
        import codecs
        m = np.zeros(_E.V, dtype=bool)
        for i, b in enumerate(_E.table):
            if b:
                d = codecs.getincrementaldecoder("utf-8")()
                try:
                    d.decode(pend + b, final=False)
                except UnicodeDecodeError:
                    m[i] = True
        _DEAD[pend] = m
    return m


def _pending(b: bytes) -> bytes:
    """Trailing bytes of an unfinished character (the history itself is valid up to them)."""
    import codecs
    d = codecs.getincrementaldecoder("utf-8")()
    d.decode(b, final=False)
    return d.getstate()[0]


def _steps(job):
    """job = (k, T, t0, logits[n, V] float32, generated token ids): statistics of steps t0+1 .. t0+n."""
    import torch

    import c4proto as C
    from e0_atlas import decompose

    k, T, t0, lg_block, gen = job
    E = _E
    out = []
    hist = b"".join(E.table[g] for g in gen[:t0])
    for j in range(lg_block.shape[0]):
        t = t0 + j + 1
        row = lg_block[j][: E.V].astype(np.float64)
        live_lg = row[E.mask_np]
        span = float(live_lg.max() - live_lg.min())
        lg = torch.from_numpy(row).masked_fill(~torch.from_numpy(E.mask_np), -torch.inf)
        p = torch.softmax(lg, dim=-1)
        pr, _, _ = C._rep_law(E, p, k)
        dec, nodes, q, mass, stop_v, _, _ = decompose(E, pr)
        # finite-text correction
        L = (T - t - 3) / 2.0
        supp = pr > 0
        live = supp[E.anc] & supp[E.desc]
        a, d = E.anc[live], E.desc[live]
        far = ((E.klen[d] - E.klen[a]) > L) | _dead(_pending(hist))[d]
        lam_mass = np.bincount(a[far], weights=pr[d[far]], minlength=E.V)[nodes]
        mv = mass[nodes]
        lam = np.where(mv > 0, lam_mass / np.where(mv > 0, mv, 1.0), 0.0)
        corr = float((mv * np.minimum(_h2(q), _h2(lam))).sum())
        # unlock histogram over logit(q)
        with np.errstate(divide="ignore"):
            lq = np.log(q) - np.log1p(-q)
        b = np.searchsorted(EDGES, lq, side="right")      # 0 .. 201
        hM = np.bincount(b, weights=mv, minlength=NB)
        hMH = np.bincount(b, weights=stop_v, minlength=NB)
        out.append(dict(t=t, H_key=dec["H_key"], H_root=dec["H_root"], H_branch=dec["H_branch"],
                        H_stop=dec["H_stop"], corr=corr, span=span, nodes=nodes, stop_v=stop_v, hM=hM, hMH=hMH,
                        n_nodes=int(nodes.size), sumM=float(mv.sum())))
        hist += E.table[gen[t - 1]]
    return out


def _steps_timed(job):
    s = time.perf_counter()
    out = _steps(job)
    return out, 1000 * (time.perf_counter() - s)


# ---------------------------------------------------------------------------
# main side
# ---------------------------------------------------------------------------

def load_cases(path, method, max_sample):
    meta, cases = None, []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("kind") == "meta" and meta is None:
                meta = r
            if r.get("kind") != "case" or r.get("method") != method:
                continue
            if max_sample and int(r["sample"]) >= max_sample:
                continue
            if not r.get("token_ids"):
                raise SystemExit(f"case k={r['k']} sample={r['sample']} has no token_ids")
            cases.append(r)
    return meta, cases


def read_done(path):
    cases, cells = {}, set()
    if not os.path.exists(path):
        return cases, cells
    keep = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except Exception:
                continue                               # a torn last line from an interrupted run
            keep.append(line if line.endswith("\n") else line + "\n")
            if r.get("kind") == "case":
                cases[(int(r["k"]), int(r["sample"]))] = r
            elif r.get("kind") == "cell":
                cells.add(int(r["k"]))
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(keep)
    return cases, cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", default="native")
    ap.add_argument("--ks", type=int, nargs="+", default=None, help="restrict to these k (0 = Full)")
    ap.add_argument("--max-sample", type=int, default=0)
    ap.add_argument("--max-cases", type=int, default=0, help="per k; 0 = all (smoke tests)")
    ap.add_argument("--T", type=int, default=128)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--proj", choices=("dense", "sparse", "auto"), default="auto")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    meta, cases = load_cases(args.inp, args.method, args.max_sample)
    if args.ks is not None:
        cases = [c for c in cases if int(c["k"]) in set(args.ks)]
    by_k = {}
    for c in cases:
        by_k.setdefault(int(c["k"]), []).append(c)
    for k in by_k:
        by_k[k].sort(key=lambda r: int(r["sample"]))
        if args.max_cases:
            by_k[k] = by_k[k][: args.max_cases]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    done, cells_done = read_done(args.out)

    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, local_files_only=True,
                                                 dtype=torch.bfloat16).to("cuda").eval()
    V = int(model.get_output_embeddings().weight.shape[0])
    if meta and int(meta.get("V", V)) != V:
        raise SystemExit(f"V mismatch: records {meta.get('V')} vs model {V}")
    ctx = mp.get_context("spawn")
    pool = ctx.Pool(args.workers, initializer=_init, initargs=(args.model_dir, V, args.proj))
    print(f"[replay] {args.tag}: {sum(len(v) for v in by_k.values())} cases over k={sorted(by_k)}, "
          f"{len(done)} done, workers={args.workers}", flush=True)

    fh = open(args.out, "a", encoding="utf-8")
    t_fwd = t_cpu = 0.0
    t_start = time.perf_counter()
    n_steps_total = 0
    for k in sorted(by_k, key=lambda x: (x == 0, x)):
        if k in cells_done:
            continue
        acc_stop = np.zeros(V)
        hM, hMH = np.zeros(NB), np.zeros(NB)
        cell = dict(steps=0, H_key=0.0, H_root=0.0, H_branch=0.0, H_stop=0.0, corr=0.0, sumM=0.0,
                    span_max=0.0, n_nodes_max=0)
        pending = collections.deque()

        def consume():
            nonlocal t_cpu, n_steps_total, hM, hMH
            rec, ms_fwd, res = pending.popleft()
            steps, ms_cpu = res.get()
            key = (k, int(rec["sample"]))
            n = len(steps)
            t_cpu += ms_cpu / 1000
            n_steps_total += n
            # per-cell accumulators (also for cases already written: the cell line needs every case)
            for s in steps:
                acc_stop[s["nodes"]] += s["stop_v"]
                hM += s["hM"]
                hMH += s["hMH"]
                for f in ("H_key", "H_root", "H_branch", "H_stop", "corr", "sumM"):
                    cell[f] += s[f]
                cell["span_max"] = max(cell["span_max"], s["span"])
                cell["n_nodes_max"] = max(cell["n_nodes_max"], s["n_nodes"])
            cell["steps"] += n
            if key not in done:
                row = dict(kind="case", tag=args.tag, k=k, sample=int(rec["sample"]), steps=n,
                           **{f: sum(s[f] for s in steps) for f in ("H_key", "H_root", "H_branch", "H_stop",
                                                                      "corr", "sumM")},
                           span_max=max(s["span"] for s in steps),
                           H_stop_t=[round(s["H_stop"], 5) for s in steps],
                           corr_t=[round(s["corr"], 5) for s in steps],
                           ms_fwd=round(ms_fwd, 1), ms_cpu=round(ms_cpu, 1))
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()

        # one text per worker job; the GPU runs ahead by at most 2 * workers texts
        for rec in by_k[k]:
            gen = [int(x) for x in rec["token_ids"]]
            prompt_ids = list(tok(rec["prompt"])["input_ids"])
            s0 = time.perf_counter()
            with torch.no_grad():
                ids = torch.tensor([prompt_ids + gen], device="cuda")
                lg = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0]
                lg = lg[len(prompt_ids) - 1: len(prompt_ids) - 1 + len(gen)].float().cpu().numpy()
            ms_fwd = 1000 * (time.perf_counter() - s0)
            t_fwd += ms_fwd / 1000
            pending.append((rec, ms_fwd, pool.apply_async(_steps_timed, ((k, args.T, 0, lg, gen),))))
            while len(pending) >= 2 * args.workers:
                consume()
        while pending:
            consume()
        if cell["steps"] == 0:
            continue
        tot = float(acc_stop.sum())
        order = np.argsort(-acc_stop)[:TOPN]
        table = _E_table(args.model_dir, V)
        top = [(table[int(i)].decode("utf-8", "backslashreplace"), float(acc_stop[i] / tot)) for i in order
               if acc_stop[i] > 0]
        cum = np.cumsum([s for _, s in top]).round(5).tolist()
        n = cell["steps"]
        row = dict(kind="cell", tag=args.tag, k=k, texts=len(by_k[k]), steps=n,
                   **{f: cell[f] / n for f in ("H_key", "H_root", "H_branch", "H_stop", "corr", "sumM")},
                   corr_frac=cell["corr"] / cell["H_stop"] if cell["H_stop"] else 0.0,
                   span_max=cell["span_max"], n_nodes_max=cell["n_nodes_max"],
                   n_strings=int((acc_stop > 0).sum()),
                   edges=EDGES.tolist(), unlock_M=(hM / n).tolist(), unlock_MH=(hMH / n).tolist(),
                   top_stop=[(s, round(v, 6)) for s, v in top], top_stop_cum=cum)
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()
        print(f"[replay] {args.tag} k={k or 'Full'}: {len(by_k[k])} texts, {n} steps, H_stop {row['H_stop']:.4f}, "
              f"corr {100 * row['corr_frac']:.2f}% of H_stop, span_max {row['span_max']:.1f}, "
              f"top1 {cum[0]:.3f} top10 {cum[min(9, len(cum) - 1)]:.3f} top200 {cum[-1]:.3f}", flush=True)
    fh.close()
    pool.close()
    pool.join()
    if n_steps_total:
        print(f"[replay] {args.tag} timing: {n_steps_total} steps in {time.perf_counter() - t_start:.1f}s wall, "
              f"forward {t_fwd:.1f}s ({1000 * t_fwd / n_steps_total:.2f} ms/step), "
              f"cpu {t_cpu:.1f} core-s ({1000 * t_cpu / n_steps_total:.2f} ms/step/core), workers={args.workers}",
              flush=True)


_TABLE = {}


def _E_table(model_dir, V):
    if model_dir not in _TABLE:
        from transformers import AutoTokenizer

        import c4proto as C
        t = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        t.clean_up_tokenization_spaces = False
        _TABLE[model_dir] = C.token_bytes_table(t, V)[0]
    return _TABLE[model_dir]


if __name__ == "__main__":
    main()
