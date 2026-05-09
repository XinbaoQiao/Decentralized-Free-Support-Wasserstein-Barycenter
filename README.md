<div align="center">

# Decentralized Free-Support Wasserstein Barycenter

### Interpolate-then-Gossip for aligned-support decentralized barycenter computation

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square)
![Core](https://img.shields.io/badge/Core-NumPy%20%2B%20POT-4c8bf5?style=flat-square)
![Algorithm](https://img.shields.io/badge/Algorithm-Interpolate--then--Gossip-6c757d?style=flat-square)
![Scope](https://img.shields.io/badge/Scope-Research%20Code-2f855a?style=flat-square)

`local discrete measures` -> `local OT interpolation` -> `neighbor message passing` -> `decentralized barycenter estimates`

[Overview](#overview) • [Method](#method) • [Repository Scope](#repository-scope) • [Quick Start](#quick-start) • [Diagnostics](#diagnostics)

</div>

---

## Overview

This repository contains a compact implementation of **decentralized free-support Wasserstein barycenter computation**. The v1 algorithm is intentionally narrow: each node computes a local Wasserstein interpolation against its private discrete measure, then exchanges only interpolated support locations with graph neighbors through synchronous gossip.

The project does not implement BMPL, classification, prototype learning, few-shot evaluation, server-client federated training, differential privacy, partial participation, directed graphs, push-sum, asynchronous gossip, learnable support weights, or cross-node support matching.

## Method

```text
shared random support Z0
  -> per-node OT plan to local measure
  -> barycentric projection
  -> local interpolation Y_i
  -> L rounds of neighbor message-passing gossip
  -> per-node barycenter estimate B_i
```

| Concept | Implementation surface |
|---|---|
| Discrete local measures | `DiscreteMeasure` in `src/decentralized_wb/distributions.py` |
| Single-node barycenter state | `BarycenterState` with support shape `[m, d]` |
| Shared support initialization | `initialize_support(...)` in `src/decentralized_wb/initialization.py` |
| OT plan and barycentric projection | `src/decentralized_wb/ot_solver.py` and `src/decentralized_wb/interpolate.py` |
| Graph topology and mixing | `src/decentralized_wb/graph.py` and `src/decentralized_wb/mixing.py` |
| Message-passing gossip | `gossip_message_passing(...)` in `src/decentralized_wb/gossip.py` |
| End-to-end orchestration | `InterpolateThenGossipRunner` in `src/decentralized_wb/runner.py` |

### Communication Semantics

Nodes communicate only interpolated support tensors `Y_i` with shape `[m, d]` to graph neighbors. Raw samples, local distributions, OT plans, and cost matrices remain local to each node.

Dense `A^L @ Y` is provided only as an equivalence-test simulator. The runner uses message-passing gossip as the main update path.

## Repository Scope

```text
.
├── configs/
│   └── interpolate_then_gossip.yaml
├── scripts/
│   └── run_interpolate_then_gossip.py
├── src/
│   └── decentralized_wb/
│       ├── distributions.py
│       ├── gossip.py
│       ├── graph.py
│       ├── initialization.py
│       ├── interpolate.py
│       ├── metrics.py
│       ├── mixing.py
│       ├── ot_solver.py
│       └── runner.py
└── tests/
```

Not included by design: datasets, model weights, output directories, local experiment logs, cache directories, private planning notes, and downstream application pipelines.

## Supported Building Blocks

| Area | v1 support |
|---|---|
| Local measures | finite weighted point clouds |
| Support weights | fixed uniform barycenter weights |
| Initialization | deterministic shared random support, same seed for all nodes |
| OT solvers | POT EMD by default and recommended for v1; optional Sinkhorn with marginal checks and EMD fallback |
| Graphs | ring, grid, random connected, fully connected |
| Mixing | Metropolis weights for undirected doubly-stochastic gossip |
| Diagnostics | consensus, update residuals, local interpolation residual, local W2 objective estimate, dense/message equivalence |

The default config uses `ot.solver: emd`. Sinkhorn is available for experiments, but v1 treats EMD as the recommended correctness-first solver because the interpolation step divides by fixed barycenter marginals.

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
```

Run the default synthetic Interpolate-then-Gossip example:

```bash
python scripts/run_interpolate_then_gossip.py --config configs/interpolate_then_gossip.yaml
```

Run the test suite:

```bash
pytest -q
```

## Diagnostics

Each runner round records:

| Metric | Meaning |
|---|---|
| `consensus_residual` | average squared distance from each node support to the aligned support mean |
| `successive_update_residual` | average squared support movement between consecutive rounds |
| `local_interpolation_residual` | average squared movement caused by the local interpolation step |
| `estimated_global_barycenter_objective` | diagnostic average of local W2 costs |
| `gossip_equivalence_error` | norm gap between message-passing gossip and dense simulator output |

The estimated objective is a diagnostic. When it uses averaged support tensors, it relies on the v1 aligned-support-index assumption and is not a cross-node support-matching objective.

## Reference Implementation

A private read-only reference implementation was used to understand OT, Sinkhorn, barycentric projection, and interpolation patterns. Relevant repository-relative reference paths include:

- `src/federated/client.py`
- `src/federated/server.py`
- `tools/compare_barycenter.py`

No code in this repository depends on the reference implementation.

<details>
<summary>Reproducibility notes</summary>

- Default configs use explicit seeds.
- The default smoke workflow is CPU-only and uses synthetic local measures.
- Runtime outputs, caches, datasets, and model weights are intentionally excluded from the project source.
- Use repository-relative paths in configs, commands, and examples.

</details>
