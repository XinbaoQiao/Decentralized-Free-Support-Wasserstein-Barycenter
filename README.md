# Decentralized Free-Support Wasserstein Barycenter

This standalone project implements v1 of a decentralized free-support Wasserstein barycenter algorithm: Interpolate-then-Gossip.

The implementation is intentionally narrow. It computes barycenter support locations for decentralized discrete measures. It does not include BMPL, classification, prototype learning, few-shot evaluation, server-client FL training, differential privacy, directed graphs, push-sum, asynchronous updates, partial participation, learnable support weights, or support matching.

## Algorithm

Each node `i` owns a local discrete measure `nu_i` and maintains a local barycenter estimate with support `B_i.support` of shape `[m, d]`. Support weights are fixed uniform in v1.

1. All nodes start from the same deterministic random support `Z0[m, d]`.
2. Each node computes an OT plan between its local barycenter estimate and its local measure.
3. Each node computes a barycentric projection and local interpolation `Y_i`.
4. Nodes communicate only `Y_i[m, d]` to graph neighbors.
5. Nodes run `L` rounds of message-passing gossip to form the next local barycenter estimate.

Dense `A^L @ Y` exists only as an equivalence-test simulator.

## Project Layout

```text
configs/interpolate_then_gossip.yaml
scripts/run_interpolate_then_gossip.py
src/decentralized_wb/
tests/
```

The package name is `decentralized_wb`.

## Reference Implementation

A private read-only reference implementation was used to understand OT, Sinkhorn, barycentric projection, and interpolation ideas. Relevant repository-relative reference paths:

- `src/federated/client.py`
- `src/federated/server.py`
- `tools/compare_barycenter.py`

No code in this project depends on the reference repository.

## Setup

```bash
python -m pip install -e ".[test]"
```

Dependencies are declared explicitly in `pyproject.toml`: NumPy, POT, PyYAML, and pytest for tests.

## Run

```bash
python scripts/run_interpolate_then_gossip.py --config configs/interpolate_then_gossip.yaml
```

The script generates deterministic synthetic local measures and prints JSON diagnostics.

## Test

```bash
pytest -q
```
