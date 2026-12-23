# Prefix-Credit Routing: Hard Load Bounds for Causal Mixture-of-Experts Models

[![Paper PDF](https://img.shields.io/badge/Paper-Preprint%20v0.2%20(PDF)-0F766E.svg)](paper/main.pdf)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

Reference PyTorch implementation, **SM90 CuTeDSL kernels**, and full paper sources + artifacts for **Prefix-Credit Routing** ([paper/main.pdf](paper/main.pdf)).

<p align="center">
  <img src="assets/fig1_trifecta.png" alt="Routing objectives and trade-offs" width="680">
</p>

## Overview

An expert-parallel (EP) MoE layer runs at the speed of its busiest GPU. Batch capacity factors bound per-step load by budgeting across the batch, which can break causality. Cached decoding may then differ from prefill, and trainers may be unable to recompute rollout routes from scores alone.

**Prefix-Credit Routing** budgets each sequence independently on each GPU:

- Every sequence keeps an integer credit reservoir of depth $B_{\max}$ per GPU and layer, refilled on an exact rational clock at $c$ times the fair rate ($r = c\bar{k}/G$).
- Each admitted call spends one credit, and lower-ranked candidates require larger reserves ($1 = \theta_1 \le \dots \le \theta_{\bar{k}}$), reserving credits for first choices during bursts.
- A per-token, per-GPU cap $m$ bounds every single decode step at $mG/\bar{k}$ times fair share.
- With fixed router scores, tie-breaking, placement and phase schedule, admission is **bit-identical** across batches and repackings that preserve document boundaries and initial states, and cached decoding reproduces prefill.

<p align="center">
  <img src="assets/fig2_mechanism.png" alt="Budgeting along the prefix" width="760">
</p>

## Headline Results

| Experiment | Metric | Result |
| :--- | :--- | :--- |
| **Marin MoE pretraining** ($d=512$, 1.44B tok & $d=768$, 4.42B tok) | Held-out NLL shift vs. bias-balanced baseline | $\le 0.11\%$ (<3% paired step overhead at $d=512$); cuts unbounded Dolma code and C++ peaks by 28–35% at $d=768$ |
| **Qwen3-30B-A3B without retraining** (16 GPUs, MATH-500) | $\Delta$NLL vs. unbounded top-8 at $c=1.5$ | $+0.0060$ nats ($2.21\times \to 1.56\times$ load), matching non-causal GShard-CF |
| **Greedy MATH-500 generation** (500 problems, 16 GPUs) | Accuracy change with deep graded credits and cap $m=2$ ($4.0\times$ max decode) | $-1.2$ pp vs. $70.8\%$ top-8 (95% CI spans zero; naive clipping: $-8.4$ pp) |
| **Two-node 16×H100 GRPO trainer** (Qwen3-30B-A3B) | Paired-median step speedup over unbounded top-8 | **+15.5%** in SonicMoE (`0 MB` weight traffic, $+0.004$ nats); **+16.0%** alone / **+23.1%** stacked with overlapped LLEP on grouped GEMMs |
| **SM90 CuTeDSL kernels** (H100, $B=4, T=2048, G=16, K=8, B_{\max}=64$) | Prefill scan / fused decode latency | **58.4 µs** prefill ($16.1\times$ over sequential) / **12.3 µs** decode per layer |

## Installation

```bash
pip install -e .

# Optional: SM90 CuTeDSL kernels (verified on NVIDIA H100/H200 Hopper GPUs)
pip install -e ".[cuda]"
```

The package runs on CPU or any CUDA GPU with a pure-PyTorch reference fallback whenever `nvidia-cutlass-dsl` is not installed or the GPU is older than SM90 (`backend="auto"`), and automatically dispatches to the dynamic-shape SM90 CuTeDSL kernels on supported Hopper+ GPUs (`B_max <= 127` for parallel-chunked prefill, `K <= 32` for fused decode). Pass `backend="cutedsl"` to require CuTeDSL explicitly.

## Quickstart

```python
import torch
from prefix_credit import (
    CreditTables,
    PrefixCreditConfig,
    prefix_credit_admit,
    prefix_credit_decode_step,
)

cfg = PrefixCreditConfig(
    N=128,                                  # routed experts
    G=16,                                   # expert-parallel groups (GPUs)
    K=8,                                    # top-k candidates per token
    c_shard=1.5,                            # refill rate relative to fair share
    B_max=64,                               # reservoir depth
    B_0=32,                                 # initial balance at document start
    rank_thresholds=(1, 1, 8, 8, 16, 16, 24, 24),
    per_token_shard_cap=2,                  # bounds each decode step at m*G/K = 4x
)
device = "cuda" if torch.cuda.is_available() else "cpu"
tables = CreditTables.build(cfg, device)

B, T = 4, 2048
ids = torch.randint(0, cfg.N, (B, T, cfg.K), device=device, dtype=torch.int32)
weights = torch.softmax(torch.randn(B, T, cfg.K, device=device), dim=-1)
valid = torch.ones((B, T), device=device, dtype=torch.bool)
bos = torch.zeros_like(valid); bos[:, 0] = True
bal = tables.initial.expand(B, -1).clone()
pos = torch.zeros(B, device=device, dtype=torch.int64)
# Document-stable phase (e.g. a document ID hash or zero), never the batch index,
# so admission stays bit-identical under arbitrary batch permutation and repacking.
phase = torch.zeros(B, device=device, dtype=torch.int64)

# Prefill / packed trainer microbatch (uses SM90 CuTeDSL parallel-chunked scan on CUDA)
res = prefix_credit_admit(ids, weights, tables, valid, bos, bal, pos, phase)
# res.admitted_mask: [B, T, K] bool
# res.weights:       [B, T, K] mass-preserving rescaled weights (0 on blocked slots)
# res.bal_out:       [B, G] int32 exit credit state
# res.t_doc_out:     [B] int64 exit document position

# Single-step autoregressive decode (uses fused CuTeDSL decode kernel on CUDA)
step = prefix_credit_decode_step(
    ids[:, :1], weights[:, :1], tables, valid[:, :1],
    torch.zeros((B, 1), device=device, dtype=torch.bool),
    res.bal_out, res.t_doc_out, phase,
)
```

## SM90 CuTeDSL Kernel Architecture

For a fixed token, one GPU's balance update maps $\{0, \dots, B_{\max}\}$ to itself, and these transition maps compose associatively. In [`prefix_credit/kernels/cutedsl.py`](prefix_credit/kernels/cutedsl.py), layouts are marked dynamic along batch/sequence/chunk dimensions so one prefill and one decode compilation cover all $(B, T)$ shapes without per-length JIT misses:

1. **Prefill (`B_max <= 127`, 6-kernel parallel-chunked scan):**
   - *Prepare & clock starts:* warp-scan 64-token chunks to resolve expert groups, document summaries, and per-chunk clock residues.
   - *Chunk LUT (`B × G × ceil(T/64)` blocks):* each block tabulates its chunk's exit balance for every entry balance $b \in \{0, \dots, B_{\max}\}$.
   - *Compose (`B × G` blocks):* chains chunk LUTs from the clamped entry balance to obtain every chunk's exact entry balance.
   - *Emit & combine (`B × G × ceil(T/64)` + `B × tiles` blocks):* replays chunks in parallel, emits bit-exact masks, rescales admitted weights to preserve each token's proposed weight mass, and reduces per-GPU counts. (For `B_max > 127`, `backend="auto"` falls back to the reference scan and `backend="cutedsl"` uses a sequential CuTeDSL scan.)
2. **Fused decode (`T = 1, K <= 32`, `B × ceil(G/8)` two-warp blocks):** warp 0 updates up to 8 group balances/counts per tile while warp 1 (tile 0) emits candidate masks and mass-preserving weights in a single launch (**12.3 µs/layer** on H100).

Run the standalone GPU benchmark and pointer-rebind determinism check:

```bash
python benchmarks/benchmark_cutedsl.py --B 4 --T 2048 --G 16 --N 128 --K 8 --B-max 64 --compare-sequential
```

## Tests & Paper Reproduction

**Included in this repository:**
- **Admission rule & SM90 CuTeDSL kernels:** full CPU/CUDA bit-exactness tests (`pytest`) and H100/H200 prefill/decode kernel benchmarks (`benchmarks/benchmark_cutedsl.py`).
- **Paper figures, tables, and PDF:** data figures and LaTeX number macros regenerate directly from the committed JSON artifacts in [`report/artifacts/`](report/artifacts/).
- **Large-scale training & RL runs:** the raw JSON results for Marin pretraining, Qwen3-30B-A3B / OLMoE evaluations, and two-node 16×H100 GRPO trainer benchmarks are included in `report/artifacts/`. A standalone reference script for the Table 1 pretraining runs is planned as a follow-up, and native `prime-rl` integration is being prepared upstream.

Run the test suite (CPU tests run in GitHub CI and verify exact conservative rational clock arithmetic, Proposition 1 bounds, batch-permutation/repacking invariance, mass-preserving rescaling + gradients, and chunk-LUT composition; hardware-gated CuTeDSL parity, dynamic-shape cache reuse, singleton-stride, and CUDA Graph tests run automatically on SM90+ GPUs with `.[cuda]` installed):

```bash
pytest
```

Regenerate paper data figures, tables and macros (`paper/figures/*.tex`) from the committed artifacts in [`report/artifacts/`](report/artifacts/), then rebuild [`paper/main.pdf`](paper/main.pdf):

```bash
python3 paper/build_figures.py
cd paper && tectonic main.tex
```

## Repository Structure

```text
prefix-credit-routing/
├── prefix_credit/
│   ├── clock.py              # Conservative rational RefillClock, initial_credits, mass-preserving rescaling
│   └── kernels/cutedsl.py    # Dynamic-(B,T) SM90 CuTeDSL prefill + fused decode + PyTorch reference
├── benchmarks/
│   └── benchmark_cutedsl.py  # H100/H200 kernel timing, pointer-rebind check & CUDA profiler harness
├── tests/                    # Clock, invariants, and CuTeDSL bit-exactness suite
├── paper/                    # Preprint PDF, LaTeX sources, vector TikZ figures, build_figures.py
└── report/artifacts/         # Raw JSON experiment artifacts backing every table and figure
```

## Citation

```bibtex
@misc{trom2026prefixcredit,
  title  = {Prefix-Credit Routing: Hard Load Bounds for Causal Mixture-of-Experts Models},
  author = {Trom, Benjamin},
  year   = {2026},
  note   = {Preprint v0.2, \url{https://github.com/limiteinductive/prefix-credit-routing}}
}
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
