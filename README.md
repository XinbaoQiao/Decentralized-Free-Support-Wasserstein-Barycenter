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

<p align="center">
  <a href="assets/fixed_vs_free_support_compact_final_with_refs.pdf">
    <img src="assets/fixed_vs_free_support_compact_final_with_refs.png" alt="Fixed-support and free-support Wasserstein barycenter comparison" width="900">
  </a>
</p>

<p align="center">
  <a href="theory_roadmap.pdf">
    <img src="assets/theory_roadmap.png" alt="Theory roadmap" width="900">
  </a>
</p>

### 3D Point-Cloud Demo

<p align="center">
  <img src="assets/3d_point_cloud/decentralized_pointcloud_barycenter.gif" alt="Decentralized point-cloud barycenter evolution" width="900">
</p>

### Discrete Point-Cloud Demo

<p align="center">
  <img src="assets/demo_topology_gifs/local_data/local_data_montage.png" alt="Local discrete point-cloud client data" width="450">
</p>

<p align="center">
  <strong>Fully connected</strong><br>
  <img src="assets/demo_topology_gifs/topology_animations/fully-connected.gif" alt="Fully connected topology point-cloud barycenter animation" width="900">
</p>

<p align="center">
  <strong>Grid</strong><br>
  <img src="assets/demo_topology_gifs/topology_animations/grid.gif" alt="Grid topology point-cloud barycenter animation" width="900">
</p>

<p align="center">
  <strong>Ring</strong><br>
  <img src="assets/demo_topology_gifs/topology_animations/ring.gif" alt="Ring topology point-cloud barycenter animation" width="900">
</p>

<p align="center">
  <strong>Star</strong><br>
  <img src="assets/demo_topology_gifs/topology_animations/star.gif" alt="Star topology point-cloud barycenter animation" width="900">
</p>

<p align="center">
  <strong>Erdos-Renyi</strong><br>
  <img src="assets/demo_topology_gifs/topology_animations/erdos-renyi.gif" alt="Erdos-Renyi topology point-cloud barycenter animation" width="900">
</p>

<p align="center">
  <strong>Exponential</strong><br>
  <img src="assets/demo_topology_gifs/topology_animations/exponential.gif" alt="Exponential topology point-cloud barycenter animation" width="900">
</p>

## Method

```text
shared random support Z0
  -> synchronous variant step
  -> per-node barycenter estimate B_i
```

| Concept | Implementation surface |
|---|---|
| Discrete local measures | `DiscreteMeasure` in `src/decentralized_wb/distributions.py` |
| 1D continuous local measures | `Uniform1D`, `Gaussian1D`, and `Exponential1D` in `src/decentralized_wb/continuous.py` |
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

For v1 continuous measures, the core algorithm supports exact one-dimensional semi-discrete projection for `Uniform1D`, `Gaussian1D`, and `Exponential1D`. Given atomic barycenter support, atoms are sorted on the line, barycenter weights define cumulative quantile intervals of the target continuous distribution, and each atom maps to the conditional mean of its interval. Higher-dimensional continuous measures are intentionally unsupported rather than approximated by samples.

The default runner exposes a `measure.family` config switch for reviewer-facing experiments:

```yaml
measure:
  family: exponential_1d  # discrete_synthetic, uniform_1d, gaussian_1d, exponential_1d
```

The continuous families require `dimension: 1`. `uniform_1d` is bounded and non-Gaussian, `gaussian_1d` is symmetric and unbounded, and `exponential_1d` is skewed and non-Gaussian.

### Communication Semantics

Nodes communicate only support tensors with shape `[m, d]` to graph neighbors. For `interpolate_then_gossip`, the communicated tensor is the interpolated support `Y_i`. For `gossip_then_interpolate`, the communicated tensor is the current support before local interpolation. Raw samples, local distributions, OT plans, and cost matrices remain local to each node.

Dense `A^L @ support_stack` is provided only as an equivalence-test simulator. The runner uses message-passing gossip as the main update path.

## Repository Scope

```text
.
├── assets/
│   ├── fixed_vs_free_support_compact_final_with_refs.{png,pdf}
│   └── reference_cat_top_right_crop.png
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
| Local measures | finite weighted point clouds, exact 1D continuous families |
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

Run the larger-agent graph analogue:

```bash
python scripts/run_interpolate_then_gossip.py --config configs/large_graph_mnist_style.yaml
```

### Minimal A2DWB and Ours--Sinkhorn reproduction

The repository includes a compact, CPU-only reproduction entry point for the
controlled A2DWB baseline and our free-support Sinkhorn variant. Both methods
use the same deterministic truncated-Gaussian data and report an external
exact-EMD objective. Sinkhorn fallback to EMD is disabled and solver use is
recorded by purpose.

Install the reference-tested numerical stack:

```bash
python -m pip install -r requirements-repro.txt
```

The tested platform is CPython 3.13.9 on Linux/x86-64. The A2DWB numerical
audit requires `numpy.longdouble` to have wider precision than `float64`, which
is not true on every platform.

Run the seconds-scale smoke profile, which uses the safer
`sinkhorn_reg=0.05` on its small problem:

```bash
python scripts/run_a2dwb_sinkhorn_repro.py --profile quick
```

The JSON printed to stdout contains all resolved seeds and method parameters.
To save it, use a local ignored output path:

```bash
python scripts/run_a2dwb_sinkhorn_repro.py \
  --profile quick \
  --seed 3407 \
  --output outputs/repro/a2dwb_sinkhorn_seed_3407.json
```

The `figure3` profile freezes the current 1,024-agent, 500-round contract,
including `beta=0.2`, `gamma=0.01`, and Sinkhorn regularization `0.01`. It is
compute-intensive, is never selected by default, and is not executed in CI:

```bash
python scripts/run_a2dwb_sinkhorn_repro.py \
  --profile figure3 \
  --seed 3407 \
  --output outputs/repro/figure3_seed_3407.json
```

These are controlled implementations for reproducible comparison, not
paper-exact numerical reproductions. Generated JSON remains local and is not
versioned.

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
| `gossip_steps` | actual gossip depth used on this round; may come from a schedule |

The estimated objective is a diagnostic. When it uses averaged support tensors, it relies on the v1 aligned-support-index assumption and is not a cross-node support-matching objective.

### Increasing-depth theory audit

The core runner also accepts a deterministic per-round gossip-depth schedule.
`log_squared` uses the natural-log rule
`S_r = ceil((log(r + 2))^2)` with zero-based round index `r`. The existing
Figure 3/1024-agent scene can be audited with fixed `S=3` versus this schedule
using only our method:

```bash
python scripts/run_increasing_gossip_depth_experiment.py \
  --config configs/theory_increasing_gossip_depth_1024.yaml
```

The run writes one `per_round.csv` and one `per_round.jsonl` below each
variant/seed directory, plus `summary.json`, `comparison_summary.csv`, and a
recoverable `manifest.json`. The stationarity field is an observable support-
motion residual proxy, not a theorem certificate.

### Measured Pareto efficiency audit

The reviewer-facing efficiency audit uses four minimized dimensions: exact WB
objective, actual elapsed wall-clock, transmitted bytes, and processed OT
cost-matrix entries. The Gaussian and MNIST ten-round probes preserve their
existing data, topology, algorithm, seed, and thread settings while measuring
exactly ten real rounds; no 100/100-round or 5,000/100-round linear scaling is
used in the primary Pareto output.

```bash
python scripts/run_gaussian_pareto_probe.py \
  --config configs/gaussian_pareto_probe_1024.yaml \
  --output-root outputs/gaussian_pareto_probe_1024 \
  --seeds 3407 3419 3431 3443 3457

python scripts/run_mnist_fixed_vs_free.py \
  --config configs/mnist_pareto_probe_1024.yaml

python scripts/analyze_pareto_frontiers.py \
  --output-dir outputs/pareto_analysis
```

The analyzer writes `pareto_points.csv/json`, a four-dimensional frontier,
Gaussian/MNIST PNG/PDF plots, and `pareto_report.md`. Existing stable-round
resource totals and unequal-horizon MNIST totals remain available as explicitly
non-primary audit slices.

<details>
<summary>Reproducibility notes</summary>

- Default configs use explicit seeds.
- The default smoke workflow is CPU-only and uses synthetic local measures.
- Runtime outputs, caches, datasets, and model weights are intentionally excluded from the project source.
- Use repository-relative paths in configs, commands, and examples.

</details>
