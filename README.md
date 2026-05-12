<div align="center">

# Decentralized Free-Support Wasserstein Barycenter

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square)
![Core](https://img.shields.io/badge/Core-NumPy%20%2B%20POT-4c8bf5?style=flat-square)
![Algorithm](https://img.shields.io/badge/Algorithm-Synchronous%20Gossip%20Variants-6c757d?style=flat-square)
![Scope](https://img.shields.io/badge/Scope-Research%20Code-2f855a?style=flat-square)

`local measures` -> `Wasserstein support updates` -> `neighbor message passing` -> `decentralized barycenter estimates`

[Overview](#overview) • [Method](#method) • [Repository Scope](#repository-scope) • [Quick Start](#quick-start) • [Diagnostics](#diagnostics)

</div>

---

## Overview

This repository contains a compact implementation of **decentralized free-support Wasserstein barycenter computation**. The code supports synchronous gossip variants where each node combines local Wasserstein interpolation against its private local measure with graph-neighbor support averaging.

The current codebase focuses on deterministic shared initialization, local OT interpolation, message-passing gossip, variant-controlled update order, and round-level diagnostics.

## Method

```text
shared random support Z0
  -> synchronous variant step
  -> per-node barycenter estimate B_i
```

| Concept | Implementation surface |
|---|---|
| Discrete local measures | `DiscreteMeasure` in `src/decentralized_wb/distributions.py` |
| 1D continuous local measures | `Uniform1D` and `Gaussian1D` in `src/decentralized_wb/continuous.py` |
| Single-node barycenter state | `BarycenterState` with support shape `[m, d]` |
| Shared support initialization | `initialize_support(...)` in `src/decentralized_wb/initialization.py` |
| Local projection | discrete OT barycentric projection or exact 1D semi-discrete projection |
| Discrete OT plan solver | `src/decentralized_wb/ot_solver.py` |
| Graph topology and mixing | `src/decentralized_wb/graph.py` and `src/decentralized_wb/mixing.py` |
| Message-passing gossip | `gossip_message_passing(...)` in `src/decentralized_wb/gossip.py` |
| End-to-end orchestration | `InterpolateThenGossipRunner` in `src/decentralized_wb/runner.py` |

### Algorithm Variants

The `algorithm.variant` config controls the synchronous update order:

| Variant | Round update |
|---|---|
| `interpolate_then_gossip` | local OT interpolation produces `Y_i`, then nodes gossip `Y_i` for `L` rounds |
| `gossip_then_interpolate` | nodes gossip current supports for `L` rounds, then each node runs local OT interpolation |

The default remains `interpolate_then_gossip`.

### Continuous Local Projection

The discrete branch remains unchanged: `DiscreteMeasure` uses a finite OT plan, then barycentric projection, then local interpolation.

For v1 continuous measures, the core algorithm supports exact one-dimensional semi-discrete projection for `Uniform1D` and `Gaussian1D`. Given atomic barycenter support, atoms are sorted on the line, barycenter weights define cumulative quantile intervals of the target continuous distribution, and each atom maps to the conditional mean of its interval. Higher-dimensional continuous measures are intentionally unsupported rather than approximated by samples.

### Communication Semantics

Nodes communicate only support tensors with shape `[m, d]` to graph neighbors. For `interpolate_then_gossip`, the communicated tensor is the interpolated support `Y_i`. For `gossip_then_interpolate`, the communicated tensor is the current support before local interpolation. Raw samples, local distributions, OT plans, and cost matrices remain local to each node.

Dense `A^L @ support_stack` is provided only as an equivalence-test simulator. The runner uses message-passing gossip as the main update path.

## Repository Scope

```text
.
├── configs/
│   └── interpolate_then_gossip.yaml
├── scripts/
│   └── run_interpolate_then_gossip.py
├── src/
│   └── decentralized_wb/
│       ├── continuous.py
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

Generated runtime assets should remain local and untracked, including datasets, model weights, output directories, logs, cache directories, and experiment dumps.

## Supported Building Blocks

| Area | v1 support |
|---|---|
| Local measures | finite weighted point clouds |
| Support weights | fixed uniform barycenter weights |
| Initialization | deterministic shared random support, same seed for all nodes |
| OT solvers | POT EMD by default and recommended for v1; optional Sinkhorn with marginal checks and EMD fallback |
| Algorithm variants | `interpolate_then_gossip`, `gossip_then_interpolate` |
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

Run the default synthetic example:

```bash
python scripts/run_interpolate_then_gossip.py --config configs/interpolate_then_gossip.yaml
```

Switch the update order by editing:

```yaml
algorithm:
  variant: gossip_then_interpolate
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

<details>
<summary>Reproducibility notes</summary>

- Default configs use explicit seeds.
- The default smoke workflow is CPU-only and uses synthetic local measures.
- Runtime outputs, caches, datasets, and model weights are intentionally excluded from the project source.
- Use repository-relative paths in configs, commands, and examples.

</details>
