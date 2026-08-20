#!/usr/bin/env python3
"""Minimal controlled A2DWB versus Ours--Sinkhorn reproduction entry point."""

from __future__ import annotations

import argparse
from importlib.metadata import version as package_version
import json
import math
from pathlib import Path
import platform
import sys
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from decentralized_wb.baselines import zhang2023  # noqa: E402
from decentralized_wb.distributions import DiscreteMeasure  # noqa: E402
from decentralized_wb.graph import build_graph_topology  # noqa: E402
from decentralized_wb.metrics import estimated_consensus_barycenter_objective  # noqa: E402
from decentralized_wb.mixing import build_mixing_matrix  # noqa: E402
from decentralized_wb.ot_solver import (  # noqa: E402
    get_ot_solver_audit,
    reset_ot_solver_audit,
)
from decentralized_wb.runner import InterpolateThenGossipRunner  # noqa: E402

CONFIG_PATH = PROJECT_ROOT / "configs" / "a2dwb_sinkhorn_repro.yaml"


def _load_profile(profile: str) -> tuple[dict[str, Any], str]:
    payload = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("profiles"), dict):
        raise ValueError("reproduction config must define a profiles mapping")
    settings = payload["profiles"].get(profile)
    if not isinstance(settings, dict):
        raise ValueError(f"unknown profile: {profile}")
    return settings, str(payload.get("claim_tier", "controlled-baseline"))


def _gaussian_parameters(num_agents: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    parameters: list[tuple[np.ndarray, np.ndarray]] = []
    for index in range(num_agents):
        angle = phase + 2.0 * np.pi * index / num_agents
        mean = np.array([0.5 + 0.3 * np.cos(angle), 0.5 + 0.3 * np.sin(angle)])
        mean += rng.normal(0.0, 0.04, size=2)
        mean = np.clip(mean, 0.2, 0.8)
        rotation_angle = float(rng.uniform(0.0, np.pi))
        c, s = np.cos(rotation_angle), np.sin(rotation_angle)
        rotation = np.array([[c, -s], [s, c]])
        stretch = float(rng.uniform(0.85, 1.25))
        covariance = rotation @ np.diag([(0.10 * stretch) ** 2, (0.045 / stretch) ** 2]) @ rotation.T
        parameters.append((mean, covariance))
    return parameters


def _sample_measure(
    rng: np.random.Generator,
    mean: np.ndarray,
    covariance: np.ndarray,
    support_size: int,
) -> DiscreteMeasure:
    accepted: list[np.ndarray] = []
    batch_size = max(256, 8 * support_size)
    for _ in range(100):
        draws = rng.multivariate_normal(mean, covariance, size=batch_size)
        inside = np.all((draws >= 0.0) & (draws <= 1.0), axis=1)
        accepted.extend(draws[inside])
        if len(accepted) >= support_size:
            break
    if len(accepted) < support_size:
        raise RuntimeError("truncated-Gaussian rejection sampler did not collect enough points")
    support = np.asarray(accepted[:support_size], dtype=np.float64)
    weights = np.full(support_size, 1.0 / support_size, dtype=np.float64)
    return DiscreteMeasure(support=support, weights=weights)


def _dataset(settings: dict[str, Any], seed: int) -> tuple[list[DiscreteMeasure], list[DiscreteMeasure]]:
    parameters = _gaussian_parameters(int(settings["num_agents"]), seed)
    train_rng = np.random.default_rng(seed + 1)
    eval_rng = np.random.default_rng(seed + 2)
    train = [
        _sample_measure(train_rng, mean, covariance, int(settings["local_support_size_train"]))
        for mean, covariance in parameters
    ]
    evaluation = [
        _sample_measure(eval_rng, mean, covariance, int(settings["local_support_size_eval"]))
        for mean, covariance in parameters
    ]
    return train, evaluation


def _grid_support(num_atoms: int) -> np.ndarray:
    side = math.isqrt(num_atoms)
    if side * side != num_atoms:
        raise ValueError("num_atoms must be a perfect square for deterministic grid initialization")
    axis = (np.arange(side, dtype=np.float64) + 0.5) / side
    x, y = np.meshgrid(axis, axis, indexing="xy")
    return np.column_stack((x.ravel(), y.ravel()))


def _assert_sinkhorn_audit(audit: dict[str, Any], *, num_agents: int, rounds: int) -> None:
    scopes = audit["scopes"]
    expected = {
        "update_local_ot": (num_agents * rounds, "sinkhorn"),
        "round_diagnostic": (num_agents * rounds, "sinkhorn"),
        "exact_emd_evaluation": (num_agents, "emd"),
        "unspecified": (0, "none"),
    }
    for scope_name, (calls, solver) in expected.items():
        scope = scopes[scope_name]
        if scope["effective_solver_status"] != solver:
            raise RuntimeError(f"{scope_name} used {scope['effective_solver_status']}, expected {solver}")
        if sum(scope["effective_solver"].values()) != calls:
            raise RuntimeError(f"{scope_name} recorded an unexpected call count")
        if scope["fallback_count"] or scope["nonconverged_count"]:
            raise RuntimeError(f"{scope_name} recorded fallback or nonconvergence")


def run_experiment(profile: str = "quick", seed: int = 3407) -> dict[str, Any]:
    settings, claim_tier = _load_profile(profile)
    train_measures, evaluation_measures = _dataset(settings, seed)
    num_agents = int(settings["num_agents"])
    rounds = int(settings["rounds"])
    support = _grid_support(int(settings["num_atoms"]))
    adjacency = build_graph_topology(num_agents, str(settings["topology"]), seed=seed + 20)
    mixing = build_mixing_matrix(adjacency, method=str(settings["mixing_method"]))

    a2dwb_config = settings["a2dwb"]
    a2dwb = zhang2023.run(
        measures=train_measures,
        evaluation_measures=evaluation_measures,
        fixed_support=support,
        adjacency_matrix=adjacency,
        rounds=rounds,
        beta=float(a2dwb_config["beta"]),
        gamma=float(a2dwb_config["gamma"]),
        batch_size=int(a2dwb_config["batch_size"]),
        evaluation_solver="emd",
        seed=seed,
        num_workers=int(settings["num_workers"]),
    )

    reset_ot_solver_audit()
    ours_runner = InterpolateThenGossipRunner(
        measures=train_measures,
        initial_support=support,
        mixing_matrix=mixing,
        gossip_steps=int(settings["gossip_steps"]),
        rounds=rounds,
        eta=float(settings["eta"]),
        solver="sinkhorn",
        sinkhorn_reg=float(settings["sinkhorn_reg"]),
        num_workers=int(settings["num_workers"]),
        compute_gossip_equivalence=False,
        allow_emd_fallback=False,
    )
    ours = ours_runner.run(retain_history=False)
    consensus_support = np.mean(ours.final_state.supports, axis=0)
    ours_objective = estimated_consensus_barycenter_objective(
        consensus_support,
        ours.final_state.weights,
        evaluation_measures,
        solver="emd",
        num_workers=int(settings["num_workers"]),
        audit_scope="exact_emd_evaluation",
        allow_emd_fallback=False,
    )
    solver_audit = get_ot_solver_audit()
    _assert_sinkhorn_audit(solver_audit, num_agents=num_agents, rounds=rounds)

    return {
        "schema_version": 1,
        "claim_tier": claim_tier,
        "profile": profile,
        "seed": int(seed),
        "software": {
            "python": platform.python_version(),
            "numpy": package_version("numpy"),
            "scipy": package_version("scipy"),
            "pot": package_version("POT"),
            "pyyaml": package_version("PyYAML"),
        },
        "benchmark": {
            "kind": "deterministic_truncated_gaussian",
            "num_agents": num_agents,
            "data_seed": int(seed),
            "train_sample_seed": int(seed) + 1,
            "eval_sample_seed": int(seed) + 2,
            "graph_seed": int(seed) + 20,
            "local_support_size_train": int(settings["local_support_size_train"]),
            "local_support_size_eval": int(settings["local_support_size_eval"]),
            "num_atoms": int(settings["num_atoms"]),
            "rounds": rounds,
            "topology": str(settings["topology"]),
            "mixing_method": str(settings["mixing_method"]),
        },
        "metric": "mean_squared_W2_exact_emd",
        "methods": {
            "a2dwb_controlled_baseline": {
                "method_id": a2dwb.method_id,
                "beta": float(a2dwb_config["beta"]),
                "gamma": float(a2dwb_config["gamma"]),
                "batch_size": int(a2dwb_config["batch_size"]),
                "evaluation_solver": "emd",
                "objective": float(a2dwb.trajectory["objective_values"][-1]),
            },
            "ours_sinkhorn": {
                "method_id": "ours_decentralized_free_support_itg_sinkhorn",
                "training_solver": "sinkhorn",
                "sinkhorn_reg": float(settings["sinkhorn_reg"]),
                "eta": float(settings["eta"]),
                "gossip_steps": int(settings["gossip_steps"]),
                "allow_emd_fallback": False,
                "evaluation_solver": "emd",
                "objective": float(ours_objective),
                "solver_audit": solver_audit,
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("quick", "figure3"), default="quick")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run_experiment(profile=args.profile, seed=args.seed)
    rendered = json.dumps(result, indent=2, sort_keys=True)
    if args.output is None:
        print(rendered)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
