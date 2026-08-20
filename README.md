# Decentralized Free-Support Wasserstein Barycenter

This repository provides a compact CPU-oriented implementation of synchronous decentralized free-support Wasserstein barycenter computation. It includes local optimal-transport interpolation, graph mixing, and two update-order variants.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install -r requirements-repro.txt
```

## Entry points

Run the default synthetic example:

```bash
python scripts/run_interpolate_then_gossip.py \
  --config configs/interpolate_then_gossip.yaml
```

Run the larger sparse-graph example:

```bash
python scripts/run_interpolate_then_gossip.py \
  --config configs/large_graph_mnist_style.yaml
```

Run the quick controlled comparison:

```bash
python scripts/run_a2dwb_sinkhorn_repro.py --profile quick
```

Both programs print structured JSON to standard output. The second program accepts `--output PATH` for an optional JSON file; keep generated files under the ignored `outputs/` directory.

## Configurations

- `configs/interpolate_then_gossip.yaml` — small deterministic synthetic run using interpolate-then-gossip.
- `configs/large_graph_mnist_style.yaml` — larger sparse-graph analogue using synthetic two-dimensional measures.
- `configs/a2dwb_sinkhorn_repro.yaml` — quick and figure-scale profiles for the controlled A2DWB/Sinkhorn comparison.

## Scope

The first two configurations are runnable synthetic examples of decentralized free-support barycenter updates. The A2DWB/Sinkhorn entry point is a controlled reproduction variant with deterministic truncated-Gaussian data and an exact-EMD evaluation objective. It is not a paper-exact numerical reproduction; the reported scope is limited to the settings encoded in the supplied configuration.

No datasets, model weights, or generated results are included. Re-running a command produces fresh results from its explicit seed and configuration.
