# Coin projection

Code for **Optimal Single-History Tokenization Disambiguation for Provably Secure Linguistic Steganography**
([arXiv:2611.17091](https://arxiv.org/abs/2611.17091)).

Coin projection lets a provably secure steganographic sender keep a single token history while the receiver,
who sees only text, decodes without error. This repository contains the scheme, the baselines it is compared
with, and the scripts behind the paper's experiments.

## Layout

```
protocol/            sender and receiver for all methods
  c4proto.py           protocol, range coder, baselines (SyncPool, hub-drop, Basic, MWIS, Native, Discop)
  coin_core.py         coin projection
  las_adapter.py       LAS, run from its public release
  retoksync_adapter.py ReTokSync, implemented from its paper
  run_8b_serial.sh     experiment driver; its header lists the stages
  checks/              self-checks and the numerical check of the bounds
plots/               tables, number macros and the two data figures, from the run records
analysis/            diagnostics (Stepwise consistency, tokenizer origin)
data/fetch_c4.py     C4 prompts
tools/               export of run records without the texts
```

## Setup

Python 3.12 and one NVIDIA GPU (we used an RTX 5090).

```bash
pip install -r requirements.txt
python data/fetch_c4.py --lang en      # also zh, ja
```

Models (Hugging Face): `meta-llama/Llama-3.1-8B`, `Qwen/Qwen3-8B-Base`, `llm-jp/llm-jp-3-7.2b`, in
`models/Meta-Llama-3.1-8B`, `models/Qwen3-8B-Base` and `models/llm-jp-3-7.2b` (or another root given as `M=`).

Two baselines run on their original public implementations, Stepwise (Consistency) and LAS (stegtext-framework),
cloned at fixed commits and imported at run time:

```bash
git clone https://github.com/ryehr/Consistency && git -C Consistency checkout 962473d
git clone https://github.com/lxjf12138/stegtext-framework && git -C stegtext-framework checkout 041ea1b
export STEPWISE_SRC=$PWD/Consistency/src LAS_RELEASE=$PWD/stegtext-framework
```

## Usage

Quick check on small models (Llama-3.2-3B, Qwen3-4B-Base, llm-jp-3-3.7b), and the bounds on random prefix forests (CPU):

```bash
SCALE=smoke ./protocol/run_8b_serial.sh R0
python -I protocol/checks/check_theory.py
```

Full experiments (about two GPU-days) and the tables:

```bash
OUT=$PWD/runs_8b ./protocol/run_8b_serial.sh R0 R9 R1 F R5 R2 R4 T TB R9b R6 R8 R8c P R8s R10 R11 R1x R2r RS
for s in make_figs make_extra make_rts make_review make_replay; do
  python -I plots/$s.py --runs runs_8b --out results/tables
done
python -I plots/fig_plots.py
```

Sender and receiver agree bit for bit on the same software stack; on other hardware, results reproduce
statistically. Keys in the experiments are derived from a fixed rule so that runs can be repeated; a deployment
needs a secret random key and a fresh nonce per message.

## License

MIT. The external baselines keep their own licenses. Discop is reimplemented from its paper and the
[official coder](https://github.com/comydream/provably-secure-steganography); no code is copied from it.

## Citation

Please cite [arXiv:2611.17091](https://arxiv.org/abs/2611.17091); BibTeX is on its abstract page.
