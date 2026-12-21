# Decentralized Free-Support Barycenter

## Installation and quick start

Python 3.11 or 3.12

```sh
python -m pip install -e ".[test]"
python scripts/run_interpolate_then_gossip.py --config configs/interpolate_then_gossip.yaml
python -m pytest -q
```

## Gaussian comparison

### Quick run

```sh
python scripts/run_decentralized_baseline_comparison.py --config configs/decentralized_baseline_comparison_quick.yaml --override baselines.baheri_2025_log_gossip_sinkhorn.enabled=false --output-dir outputs/quick-check
```

### 1,024 agents

```bash
for s in 3407 3419 3431 3443 3457; do
  python scripts/run_decentralized_baseline_comparison.py \
    --config configs/decentralized_baseline_objective_curves_1024.yaml \
    --override baselines.baheri_2025_log_gossip_sinkhorn.enabled=false \
    --override seed=$s --override measure_setting.data_seed=$s \
    --override measure_setting.train_sample_seed=$((s+1)) \
    --override measure_setting.eval_sample_seed=$((s+2)) \
    --override graph.seed=$((s+20)) --output-dir outputs/gaussian/$s || exit 1
done
```

### A2DWB and Sinkhorn

Requires NumPy with higher precision for `longdouble` than for `float64`.

```sh
python scripts/run_a2dwb_sinkhorn_repro.py --profile figure3 --seed 3407
```

## MNIST digit 2

Place `train-images-idx3-ubyte` and `train-labels-idx1-ubyte` in `data/MNIST/raw/`. Run the commands in order.

```sh
python scripts/run_mnist_fixed_vs_free.py --config configs/mnist_fixed_vs_free_formal_1024.yaml
python scripts/run_mnist_free784.py --authority outputs/mnist_fixed_vs_free_formal_1024 --workers 8 --output outputs/mnist784
```

## Sharp features and stationarity

```sh
python scripts/run_sharp_features_fixed_vs_free.py --config configs/sharp_features_fixed_vs_free_formal_10.yaml
python scripts/run_stationarity.py --scene sharp10 --method exact --initialization shared --workers 2 --output outputs/sharp-stationarity
```

## Point clouds, topology and robust learning

```sh
python scripts/generate_fancy_wasserstein_scene.py --pointcloud-scenario vehicles --solver emd --rounds 40 --centralized-rounds 80 --final-figure-only
python scripts/run_topology_gossip_convergence.py --config configs/topology_gossip_convergence_1024.yaml
python scripts/run_wbdro_nodewise_consensus.py --config configs/wbdro_nodewise_consensus.yaml
```
