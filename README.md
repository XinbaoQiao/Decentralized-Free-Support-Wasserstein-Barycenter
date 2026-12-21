# Decentralized Free-Support Barycenter

Reproduction code for **Decentralized Free-Support Barycenter**. Each agent moves its support toward its local measure by optimal transport, then averages corresponding atoms with neighbors. The main experiments use exact EMD. Sinkhorn runs are separate solver comparisons.

## Start on CPU

Run from the repository root in a Python 3.11 or 3.12 environment.

```sh
python -m pip install -e ".[test]"
python scripts/run_interpolate_then_gossip.py --config configs/interpolate_then_gossip.yaml
python -m pytest -q
```

The example runs 10 rounds on a four-node ring with seed 3407. Check the printed round diagnostics. The tests cover numerical updates and small experiment runs. They do not validate the full paper results.

## Gaussian comparison

For a small run, use the following command. Inspect `baseline_comparison_metrics.json` and the resolved configuration in the output directory. The runner also implements an experimental Baheri variant, excluded from the paper comparison by the override below.

```sh
python scripts/run_decentralized_baseline_comparison.py --config configs/decentralized_baseline_comparison_quick.yaml --override baselines.baheri_2025_log_gossip_sinkhorn.enabled=false --output-dir outputs/quick-check
```

For the 1,024-agent comparison, run the following in Bash. Each seed controls the data, sample draws and graph separately. The main objective uses the network-average support.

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

For the separate Zhang A2DWB and Sinkhorn comparison, use `python scripts/run_a2dwb_sinkhorn_repro.py --profile figure3 --seed 3407`. Start with `--profile quick`. This audit requires a NumPy long double with more mantissa bits than float64, typically available on x86-64 Linux. See `requirements-repro.txt` for its reference stack.

## Other experiments

The large configurations can require substantial CPU time, RAM and disk. Use fresh output directories for independent runs. Datasets and generated results are excluded.

**MNIST digit 2.** Place the uncompressed training files `train-images-idx3-ubyte` and `train-labels-idx1-ubyte` in `data/MNIST/raw/`. Run the 78-atom comparison first. The 784-atom control reuses its saved measures and mixing matrix and retains the free-support initialization convention.

```sh
python scripts/run_mnist_fixed_vs_free.py --config configs/mnist_fixed_vs_free_formal_1024.yaml
python scripts/run_mnist_free784.py --authority outputs/mnist_fixed_vs_free_formal_1024 --workers 8 --output outputs/mnist784
```

**Sharp features and stationarity.** The first command compares fixed and moving supports. The second records exact-OT diagnostics in `per_round.csv`. Change `--initialization shared` to `independent` and select a fresh output directory for the initialization control.

```sh
python scripts/run_sharp_features_fixed_vs_free.py --config configs/sharp_features_fixed_vs_free_formal_10.yaml
python scripts/run_stationarity.py --scene sharp10 --method exact --initialization shared --workers 2 --output outputs/sharp-stationarity
```

**3D vehicle point clouds, network topology and robust learning.** These runs generate their inputs locally. The WDRO reference JSON checks numerical compatibility of the implementation. It contains no training data. Communication costs in simulations count modeled payloads.

```sh
python scripts/generate_fancy_wasserstein_scene.py --pointcloud-scenario vehicles --solver emd --rounds 40 --centralized-rounds 80 --final-figure-only
python scripts/run_topology_gossip_convergence.py --config configs/topology_gossip_convergence_1024.yaml
python scripts/run_wbdro_nodewise_consensus.py --config configs/wbdro_nodewise_consensus.yaml
```

For smaller checks, use the corresponding `*_quick.yaml` configurations. Use `--help` on individual scripts for output paths and parallelism options.
