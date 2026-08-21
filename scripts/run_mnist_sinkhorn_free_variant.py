from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from decentralized_wb.distributions import DiscreteMeasure  # noqa: E402
from decentralized_wb.fixed_support import communication_metrics  # noqa: E402
from decentralized_wb.metrics import estimated_consensus_barycenter_objective  # noqa: E402
from decentralized_wb.ot_solver import get_ot_solver_audit, reset_ot_solver_audit  # noqa: E402
from decentralized_wb.runner import InterpolateThenGossipRunner  # noqa: E402


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "mnist_fixed_vs_free_formal_1024.yaml"
DEFAULT_AUTHORITY_DIR = PROJECT_ROOT / "outputs" / "mnist_fixed_vs_free_formal_1024"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "sinkhorn_paper_variant" / "mnist"
CLAIM_TIER = "reproduction-variant"
ALLOWED_CONFIG_DIFFS = {
    ("output_dir",),
    ("free_support", "solver"),
    ("free_support", "sinkhorn_reg"),
    ("evaluation", "sinkhorn_reg"),
    ("execution", "num_workers"),
}


class ExperimentContractError(RuntimeError):
    """Raised when the solver-only reproduction contract is violated."""


def _load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ExperimentContractError(f"{path} must contain a YAML mapping")
    return value


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ExperimentContractError(f"{path} must contain a JSON object")
    return value


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_evidence(path: Path, *, relative_to: Path) -> dict[str, Any]:
    return {
        "path": path.relative_to(relative_to).as_posix(),
        "size_bytes": int(path.stat().st_size),
        "sha256": _sha256(path),
    }


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    if resolved.is_relative_to(PROJECT_ROOT):
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    return str(resolved)


def hash_authority(
    *,
    config_path: Path,
    authority_dir: Path,
) -> dict[str, Any]:
    paths = [config_path, authority_dir / "metrics.json"]
    paths.extend(
        path
        for path in sorted((authority_dir / "round_data").rglob("*"))
        if path.is_file()
    )
    evidence: dict[str, Any] = {}
    for path in paths:
        if not path.is_file():
            raise ExperimentContractError(f"missing authority file: {path}")
        key = (
            f"config/{path.name}"
            if path == config_path
            else path.relative_to(authority_dir).as_posix()
        )
        evidence[key] = {
            "size_bytes": int(path.stat().st_size),
            "sha256": _sha256(path),
        }
    return {
        "file_count": len(evidence),
        "files": evidence,
        "aggregate_sha256": hashlib.sha256(
            json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    }


def _diff_values(
    base: Any,
    variant: Any,
    *,
    prefix: tuple[str, ...] = (),
) -> dict[tuple[str, ...], tuple[Any, Any]]:
    if isinstance(base, dict) and isinstance(variant, dict):
        result: dict[tuple[str, ...], tuple[Any, Any]] = {}
        for key in sorted(set(base) | set(variant)):
            child = prefix + (str(key),)
            if key not in base:
                result[child] = (None, variant[key])
            elif key not in variant:
                result[child] = (base[key], None)
            else:
                result.update(_diff_values(base[key], variant[key], prefix=child))
        return result
    if base != variant:
        return {prefix: (base, variant)}
    return {}


def resolve_variant_config(
    base_config: dict[str, Any],
    *,
    output_dir: Path,
    max_workers: int | None,
    sinkhorn_reg: float = 0.05,
) -> dict[str, Any]:
    sinkhorn_reg = float(sinkhorn_reg)
    if not math.isfinite(sinkhorn_reg) or sinkhorn_reg <= 0.0:
        raise ExperimentContractError("--sinkhorn-reg must be finite and positive")
    variant = copy.deepcopy(base_config)
    free_cfg = dict(variant.get("free_support", {}))
    if str(free_cfg.get("solver", "")).strip().lower() != "emd":
        raise ExperimentContractError("authority free_support.solver must be emd")
    if float(free_cfg.get("sinkhorn_reg", -1.0)) != 0.05:
        raise ExperimentContractError("authority free_support.sinkhorn_reg must be 0.05")
    free_cfg["solver"] = "sinkhorn"
    free_cfg["sinkhorn_reg"] = sinkhorn_reg
    variant["free_support"] = free_cfg
    evaluation = dict(variant.get("evaluation", {}))
    if float(evaluation.get("sinkhorn_reg", -1.0)) != 0.05:
        raise ExperimentContractError("authority evaluation.sinkhorn_reg must be 0.05")
    evaluation["sinkhorn_reg"] = sinkhorn_reg
    variant["evaluation"] = evaluation
    variant["output_dir"] = (
        output_dir.relative_to(PROJECT_ROOT).as_posix()
        if output_dir.is_relative_to(PROJECT_ROOT)
        else str(output_dir)
    )
    if max_workers is not None:
        if int(max_workers) <= 0:
            raise ExperimentContractError("--max-workers must be positive")
        execution = dict(variant.get("execution", {}))
        execution["num_workers"] = int(max_workers)
        variant["execution"] = execution
    assert_solver_only_config(
        base_config,
        variant,
        expected_sinkhorn_reg=sinkhorn_reg,
    )
    return variant


def assert_solver_only_config(
    base_config: dict[str, Any],
    variant_config: dict[str, Any],
    *,
    expected_sinkhorn_reg: float = 0.05,
) -> dict[str, Any]:
    expected_sinkhorn_reg = float(expected_sinkhorn_reg)
    if not math.isfinite(expected_sinkhorn_reg) or expected_sinkhorn_reg <= 0.0:
        raise ExperimentContractError("expected Sinkhorn regularization must be finite and positive")
    differences = _diff_values(base_config, variant_config)
    unexpected = sorted(path for path in differences if path not in ALLOWED_CONFIG_DIFFS)
    if unexpected:
        formatted = ", ".join(".".join(path) for path in unexpected)
        raise ExperimentContractError(f"non solver-only config differences: {formatted}")
    solver_diff = differences.get(("free_support", "solver"))
    if solver_diff != ("emd", "sinkhorn"):
        raise ExperimentContractError(
            "required scientific change is exactly free_support.solver: emd -> sinkhorn"
        )
    evaluation = dict(variant_config.get("evaluation", {}))
    if str(evaluation.get("objective_solver", "")).strip().lower() != "emd":
        raise ExperimentContractError("evaluation.objective_solver must remain exact EMD")
    if float(evaluation.get("sinkhorn_reg", -1.0)) != expected_sinkhorn_reg:
        raise ExperimentContractError(
            f"evaluation.sinkhorn_reg must be {expected_sinkhorn_reg}"
        )
    if (
        float(dict(variant_config["free_support"]).get("sinkhorn_reg", -1.0))
        != expected_sinkhorn_reg
    ):
        raise ExperimentContractError(
            f"free_support.sinkhorn_reg must be {expected_sinkhorn_reg}"
        )
    scientific_change = {
        "free_support.solver": {"authority": "emd", "variant": "sinkhorn"}
    }
    for path in (("free_support", "sinkhorn_reg"), ("evaluation", "sinkhorn_reg")):
        if path in differences:
            old, new = differences[path]
            scientific_change[".".join(path)] = {"authority": old, "variant": new}
    return {
        "status": "passed",
        "claim_tier": CLAIM_TIER,
        "scientific_change": scientific_change,
        "operational_changes": {
            ".".join(path): {"authority": old, "variant": new}
            for path, (old, new) in differences.items()
            if path
            not in {
                ("free_support", "solver"),
                ("free_support", "sinkhorn_reg"),
                ("evaluation", "sinkhorn_reg"),
            }
        },
        "evaluation_contract": {
            "objective_solver": "emd",
            "sinkhorn_reg": expected_sinkhorn_reg,
        },
        "allow_emd_fallback": False,
    }


def _authority_round_data(authority_dir: Path, metrics: dict[str, Any]) -> Path:
    relative = str(dict(metrics.get("round_data", {})).get("directory", "round_data"))
    path = authority_dir / relative
    if not path.is_dir():
        raise ExperimentContractError(f"missing authority round-data directory: {path}")
    return path


def _baseline_files(authority_round_data: Path) -> list[Path]:
    files = []
    for path in sorted(authority_round_data.rglob("*")):
        if not path.is_file() or path.name == "manifest.json":
            continue
        if path.name.startswith("free_"):
            continue
        files.append(path)
    return files


def _copy_baseline_files(
    *,
    authority_round_data: Path,
    output_round_data: Path,
) -> dict[str, Any]:
    entries = []
    for source in _baseline_files(authority_round_data):
        relative = source.relative_to(authority_round_data)
        target = output_round_data / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        source_hash = _sha256(source)
        target_hash = _sha256(target)
        if source_hash != target_hash:
            raise ExperimentContractError(f"baseline copy hash mismatch: {relative}")
        entries.append(
            {
                "path": relative.as_posix(),
                "authority_sha256": source_hash,
                "output_sha256": target_hash,
                "size_bytes": int(source.stat().st_size),
            }
        )
    if not entries:
        raise ExperimentContractError("authority contains no reusable baseline/shared artifacts")
    return {"status": "passed", "file_count": len(entries), "files": entries}


def _load_measures(authority_round_data: Path, manifest: dict[str, Any]) -> list[DiscreteMeasure]:
    local = dict(manifest.get("local_measures", {}))
    if str(local.get("storage")) != "dense_npy":
        raise ExperimentContractError("only frozen dense_npy local measures are supported")
    supports = np.load(authority_round_data / str(local["supports"]), mmap_mode="r")
    weights = np.load(authority_round_data / str(local["weights"]), mmap_mode="r")
    if supports.ndim != 3 or weights.shape != supports.shape[:2]:
        raise ExperimentContractError("authority local-measure arrays have incompatible shapes")
    return [
        DiscreteMeasure(
            support=np.asarray(supports[index], dtype=np.float64),
            weights=np.asarray(weights[index], dtype=np.float64),
        )
        for index in range(int(supports.shape[0]))
    ]


def _checkpoint_rounds(config: dict[str, Any]) -> tuple[int, ...]:
    rounds = int(dict(config["free_support"])["rounds"])
    values = list(dict(dict(config["run"]).get("checkpoints", {})).get("free_support", []))
    normalized = sorted({int(value) for value in values})
    if 0 not in normalized or any(value < 0 or value > rounds for value in normalized):
        raise ExperimentContractError("free-support checkpoints must include 0 and lie within the horizon")
    return tuple(normalized)


def _simple_metrics(metrics: dict[str, float]) -> dict[str, float]:
    return {str(key): float(value) for key, value in metrics.items()}


def _scope_counts(scope: dict[str, Any]) -> tuple[int, int, int, int]:
    return (
        int(scope.get("sinkhorn_calls", -1)),
        int(scope.get("converged_count", -1)),
        int(scope.get("nonconverged_count", -1)),
        int(scope.get("fallback_count", -1)),
    )


def validate_solver_audit(
    audit: dict[str, Any],
    *,
    num_agents: int,
    rounds: int,
    compute_sinkhorn_objective: bool,
) -> dict[str, Any]:
    scopes = dict(audit.get("scopes", {}))
    required = {"update_local_ot", "round_diagnostic", "exact_emd_evaluation", "unspecified"}
    if set(scopes) != required:
        raise ExperimentContractError("solver audit is missing required purpose scopes")
    expected_update = int(num_agents) * int(rounds)
    expected_diagnostic = expected_update + (
        int(num_agents) if compute_sinkhorn_objective else 0
    )
    for name, expected in (
        ("update_local_ot", expected_update),
        ("round_diagnostic", expected_diagnostic),
    ):
        scope = dict(scopes[name])
        if _scope_counts(scope) != (expected, expected, 0, 0):
            raise ExperimentContractError(
                f"{name} must contain {expected} converged Sinkhorn calls and zero fallback"
            )
        if dict(scope.get("solver_requested", {})).get("sinkhorn") != expected:
            raise ExperimentContractError(f"{name} did not request Sinkhorn exclusively")
        if dict(scope.get("effective_solver", {})).get("sinkhorn") != expected:
            raise ExperimentContractError(f"{name} did not use Sinkhorn exclusively")
    exact = dict(scopes["exact_emd_evaluation"])
    if _scope_counts(exact) != (0, 0, 0, 0):
        raise ExperimentContractError("exact_emd_evaluation must not contain Sinkhorn calls")
    if dict(exact.get("solver_requested", {})).get("emd") != int(num_agents):
        raise ExperimentContractError("exact_emd_evaluation must evaluate every agent with EMD")
    if dict(exact.get("effective_solver", {})).get("emd") != int(num_agents):
        raise ExperimentContractError("exact_emd_evaluation did not use exact EMD exclusively")
    unspecified = dict(scopes["unspecified"])
    requested = dict(unspecified.get("solver_requested", {}))
    if any(int(value) != 0 for value in requested.values()):
        raise ExperimentContractError("unspecified solver-audit scope must be empty")
    if int(audit.get("fallback_count", -1)) != 0:
        raise ExperimentContractError("formal Sinkhorn run used an EMD fallback")
    if int(audit.get("nonconverged_count", -1)) != 0:
        raise ExperimentContractError("formal Sinkhorn run contains nonconverged calls")
    numeric = dict(audit.get("numeric_contract", {}))
    if numeric.get("method") != "sinkhorn" or int(numeric.get("numItermax", 0)) != 1000:
        raise ExperimentContractError("unexpected Sinkhorn numeric contract")
    return {
        "status": "passed",
        "expected_update_calls": expected_update,
        "expected_round_diagnostic_calls": expected_diagnostic,
        "expected_exact_emd_evaluation_calls": int(num_agents),
        "fallback_count": 0,
        "nonconverged_count": 0,
    }


def validate_baseline_preservation(
    authority_metrics: dict[str, Any],
    merged_metrics: dict[str, Any],
    copy_evidence: dict[str, Any],
) -> dict[str, Any]:
    authority_methods = dict(authority_metrics.get("methods", {}))
    merged_methods = dict(merged_metrics.get("methods", {}))
    required = {"fixed_support", "fixed_78"}
    if not required.issubset(authority_methods) or not required.issubset(merged_methods):
        raise ExperimentContractError("fixed_support and fixed_78 must exist in both metrics")
    for method_id in sorted(required):
        if merged_methods[method_id] != authority_methods[method_id]:
            raise ExperimentContractError(f"{method_id} metrics changed from authority")
        authority_round_data = dict(authority_metrics.get("round_data", {}))
        merged_round_data = dict(merged_metrics.get("round_data", {}))
        if merged_round_data.get(method_id) != authority_round_data.get(method_id):
            raise ExperimentContractError(
                f"{method_id} round-data manifest changed from authority"
            )
    for entry in copy_evidence.get("files", []):
        if entry["authority_sha256"] != entry["output_sha256"]:
            raise ExperimentContractError(f"baseline hash changed: {entry['path']}")
    return {
        "status": "passed",
        "methods": sorted(required),
        "artifact_count": int(copy_evidence["file_count"]),
    }


def _write_free_round_artifacts(
    *,
    runner: InterpolateThenGossipRunner,
    measures: list[DiscreteMeasure],
    mixing: np.ndarray,
    config: dict[str, Any],
    output_round_data: Path,
    progress_path: Path,
) -> tuple[dict[str, Any], list[dict[str, float]], float]:
    free_cfg = dict(config["free_support"])
    run_cfg = dict(config["run"])
    mixing_cfg = dict(config["mixing"])
    rounds = int(free_cfg["rounds"])
    checkpoints = _checkpoint_rounds(config)
    saved_rounds = tuple(value for value in checkpoints if value > 0)
    save_nodes = bool(run_cfg.get("save_checkpoint_node_states", True))
    num_atoms = int(free_cfg["num_atoms"])
    dimension = int(runner.state.supports.shape[-1])
    output_round_data.mkdir(parents=True, exist_ok=True)
    np.save(output_round_data / "free_initial_support.npy", runner.state.supports[0])
    np.save(output_round_data / "free_initial_node_supports.npy", runner.state.supports)
    np.save(output_round_data / "free_weights.npy", runner.state.weights)
    consensus_path = output_round_data / "free_consensus_support.npy"
    consensus = np.lib.format.open_memmap(
        consensus_path,
        mode="w+",
        dtype=np.float64,
        shape=(len(saved_rounds), num_atoms, dimension),
    )
    node_states = None
    if save_nodes:
        node_states = np.lib.format.open_memmap(
            output_round_data / "free_checkpoint_node_supports.npy",
            mode="w+",
            dtype=np.float64,
            shape=(len(saved_rounds), len(measures), num_atoms, dimension),
        )
    history: list[dict[str, float]] = []
    rows_path = output_round_data / "free_round_metrics.jsonl"
    progress_every = int(run_cfg.get("progress_every", 0))
    gossip_steps = int(mixing_cfg.get("gossip_steps", 3))
    local_support_total = int(sum(measure.size for measure in measures))
    start = time.perf_counter()
    with rows_path.open("w", encoding="utf-8") as handle:
        for _ in range(rounds):
            result = runner.step()
            round_value = int(result.round_idx) + 1
            metrics = _simple_metrics(result.metrics)
            if round_value in saved_rounds:
                index = saved_rounds.index(round_value)
                consensus[index] = np.asarray(result.next_supports).mean(axis=0)
                if node_states is not None:
                    node_states[index] = result.next_supports
                history.append({"round": int(result.round_idx), **metrics})
                row = {
                    "method": "free_support",
                    "round": int(result.round_idx),
                    "algorithm_variant": result.algorithm_variant,
                    "eta": float(result.eta),
                    "solver": "sinkhorn",
                    "allow_emd_fallback": False,
                    "communication_payload_shape": list(result.communication_payload_shape),
                    "communication_per_round": communication_metrics(
                        mixing,
                        gossip_steps=gossip_steps,
                        rounds=1,
                        payload_dim=num_atoms * dimension,
                    ),
                    "communication_cumulative": communication_metrics(
                        mixing,
                        gossip_steps=gossip_steps,
                        rounds=round_value,
                        payload_dim=num_atoms * dimension,
                    ),
                    "computation_per_round": {
                        "sinkhorn_call_count": int(len(measures)),
                        "ot_cost_matrix_entries": int(num_atoms * local_support_total),
                    },
                    "computation_cumulative": {
                        "sinkhorn_call_count": int(len(measures) * round_value),
                        "ot_cost_matrix_entries": int(
                            round_value * num_atoms * local_support_total
                        ),
                    },
                    "metrics": metrics,
                }
                handle.write(json.dumps(row, sort_keys=True) + "\n")
                handle.flush()
            if progress_every > 0 and (
                round_value == rounds or round_value % progress_every == 0
            ):
                _atomic_json(
                    progress_path,
                    {
                        "method": "free_support_sinkhorn",
                        "round": round_value,
                        "rounds": rounds,
                        "elapsed_seconds": float(time.perf_counter() - start),
                    },
                )
    consensus.flush()
    if node_states is not None:
        node_states.flush()
    manifest = {
        "initial_support": "free_initial_support.npy",
        "initial_node_supports": "free_initial_node_supports.npy",
        "weights": "free_weights.npy",
        "consensus_support": "free_consensus_support.npy",
        "round_metrics": "free_round_metrics.jsonl",
        "storage_mode": "checkpoint_only",
        "checkpoint_rounds": list(checkpoints),
        "checkpoint_round_to_index": {
            str(value): index for index, value in enumerate(saved_rounds)
        },
    }
    if save_nodes:
        manifest["checkpoint_node_supports"] = "free_checkpoint_node_supports.npy"
    return manifest, history, float(time.perf_counter() - start)


def run_variant(
    *,
    config_path: Path,
    authority_dir: Path,
    output_dir: Path,
    max_workers: int | None = None,
    sinkhorn_reg: float = 0.05,
) -> dict[str, Any]:
    config_path = config_path.resolve()
    authority_dir = authority_dir.resolve()
    output_dir = output_dir.resolve()
    if output_dir == authority_dir or authority_dir in output_dir.parents:
        raise ExperimentContractError("output directory must not overwrite or nest inside authority")
    base_config = _load_yaml(config_path)
    authority_metrics = _load_json(authority_dir / "metrics.json")
    authority_before = hash_authority(
        config_path=config_path,
        authority_dir=authority_dir,
    )
    variant = resolve_variant_config(
        base_config,
        output_dir=output_dir,
        max_workers=max_workers,
        sinkhorn_reg=sinkhorn_reg,
    )
    diff_evidence = assert_solver_only_config(
        base_config,
        variant,
        expected_sinkhorn_reg=sinkhorn_reg,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_round_data = output_dir / str(dict(variant["run"]).get("round_data_dir", "round_data"))
    output_round_data.mkdir(parents=True, exist_ok=True)
    authority_round_data = _authority_round_data(authority_dir, authority_metrics)
    authority_round_manifest = _load_json(authority_round_data / "manifest.json")
    copy_evidence = _copy_baseline_files(
        authority_round_data=authority_round_data,
        output_round_data=output_round_data,
    )
    (output_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(variant, sort_keys=False),
        encoding="utf-8",
    )

    measures = _load_measures(authority_round_data, authority_round_manifest)
    mixing = np.asarray(
        np.load(authority_round_data / str(authority_round_manifest["files"]["mixing_matrix"])),
        dtype=np.float64,
    )
    free_initial = np.asarray(
        np.load(authority_round_data / "free_initial_support.npy"),
        dtype=np.float64,
    )
    free_cfg = dict(variant["free_support"])
    execution = dict(variant["execution"])
    reset_ot_solver_audit()
    runner = InterpolateThenGossipRunner(
        measures=measures,
        initial_support=free_initial,
        mixing_matrix=mixing,
        gossip_steps=int(dict(variant["mixing"])["gossip_steps"]),
        rounds=int(free_cfg["rounds"]),
        eta=float(free_cfg["eta"]),
        solver="sinkhorn",
        sinkhorn_reg=float(free_cfg["sinkhorn_reg"]),
        num_workers=int(execution["num_workers"]),
        compute_gossip_equivalence=bool(
            free_cfg.get(
                "compute_gossip_equivalence",
                execution.get("compute_gossip_equivalence", False),
            )
        ),
        allow_emd_fallback=False,
    )
    free_manifest, free_history, free_seconds = _write_free_round_artifacts(
        runner=runner,
        measures=measures,
        mixing=mixing,
        config=variant,
        output_round_data=output_round_data,
        progress_path=output_dir / "progress.json",
    )
    free_support = np.asarray(runner.state.supports, dtype=np.float64).mean(axis=0)
    free_weights = np.asarray(runner.state.weights, dtype=np.float64)
    evaluation = dict(variant["evaluation"])
    if str(evaluation["objective_solver"]).lower() != "emd":
        raise ExperimentContractError("final primary objective must use exact EMD")
    evaluation_start = time.perf_counter()
    final_emd = estimated_consensus_barycenter_objective(
        free_support,
        free_weights,
        measures,
        solver="emd",
        num_workers=int(execution["num_workers"]),
        audit_scope="exact_emd_evaluation",
        allow_emd_fallback=False,
    )
    final_sinkhorn: float | None = None
    compute_sinkhorn = bool(evaluation.get("compute_sinkhorn_objective", False))
    if compute_sinkhorn:
        final_sinkhorn = estimated_consensus_barycenter_objective(
            free_support,
            free_weights,
            measures,
            solver="sinkhorn",
            sinkhorn_reg=float(evaluation["sinkhorn_reg"]),
            num_workers=int(execution["num_workers"]),
            audit_scope="round_diagnostic",
            allow_emd_fallback=False,
        )
    evaluation_seconds = float(time.perf_counter() - evaluation_start)
    audit = get_ot_solver_audit()
    audit_evidence = validate_solver_audit(
        audit,
        num_agents=len(measures),
        rounds=int(free_cfg["rounds"]),
        compute_sinkhorn_objective=compute_sinkhorn,
    )
    _atomic_json(output_dir / "solver_audit.json", audit)

    merged = copy.deepcopy(authority_metrics)
    methods = dict(merged["methods"])
    authority_free = dict(methods["free_support"])
    local_support_total = int(sum(measure.size for measure in measures))
    num_atoms = int(free_cfg["num_atoms"])
    methods["free_support"] = {
        **authority_free,
        "name": "Our free-support ITG (Sinkhorn solver)",
        "solver": "sinkhorn",
        "computation": {
            "sinkhorn_call_count": int(len(measures) * int(free_cfg["rounds"])),
            "ot_cost_matrix_entries": int(
                int(free_cfg["rounds"]) * num_atoms * local_support_total
            ),
            "theoretical_proxy": (
                "num_agents * free_rounds * num_atoms * local_support_size "
                "when local sizes are equal"
            ),
        },
        "runtime": {"total_seconds": float(free_seconds)},
        "history": free_history,
        "final_emd_objective": float(final_emd),
        "final_sinkhorn_objective": (
            None if final_sinkhorn is None else float(final_sinkhorn)
        ),
    }
    merged["methods"] = methods
    merged_runtime = dict(merged.get("runtime_by_phase", {}))
    merged_runtime["free_support_itg_seconds"] = float(free_seconds)
    merged_runtime["evaluation_seconds"] = float(evaluation_seconds)
    merged["runtime_by_phase"] = merged_runtime
    merged_round_data = copy.deepcopy(dict(authority_metrics["round_data"]))
    merged_round_data["directory"] = output_round_data.relative_to(output_dir).as_posix()
    merged_round_data["free_support"] = free_manifest
    merged["round_data"] = merged_round_data
    merged["sinkhorn_solver_only_variant"] = {
        "claim_tier": CLAIM_TIER,
        "status": "complete",
        "authority_metrics_sha256": authority_before["files"]["metrics.json"]["sha256"],
        "resolved_config": "resolved_config.yaml",
        "solver_audit": "solver_audit.json",
        "provenance": "provenance.json",
        "scientific_change": diff_evidence["scientific_change"],
        "sinkhorn_reg": float(free_cfg["sinkhorn_reg"]),
        "evaluation_objective_solver": "emd",
        "allow_emd_fallback": False,
    }
    baseline_evidence = validate_baseline_preservation(
        authority_metrics,
        merged,
        copy_evidence,
    )
    _atomic_json(output_dir / "metrics.json", merged)
    _atomic_json(output_round_data / "manifest.json", merged_round_data)

    authority_after = hash_authority(
        config_path=config_path,
        authority_dir=authority_dir,
    )
    if authority_after != authority_before:
        raise ExperimentContractError("authority drifted during the variant run")
    output_artifacts = {
        path.relative_to(output_dir).as_posix(): _file_evidence(path, relative_to=output_dir)
        for path in sorted(output_dir.rglob("*"))
        if path.is_file() and path.name != "provenance.json"
    }
    provenance = {
        "schema_version": 1,
        "status": "complete",
        "claim_tier": CLAIM_TIER,
        "paper_exact_promotion_status": "not_eligible_solver_only_variant",
        "authority": {
            "config": config_path.name,
            "output_directory": authority_dir.name,
            "before": authority_before,
            "after": authority_after,
            "unchanged": True,
        },
        "config_diff_gate": diff_evidence,
        "baseline_preservation": {
            **baseline_evidence,
            "artifacts": copy_evidence,
        },
        "solver_audit_gate": audit_evidence,
        "output_artifacts": output_artifacts,
        "render_command": (
            "python scripts/render_mnist_round_snapshots.py "
            f"--output-dir {_display_path(output_dir)} "
            f"--sinkhorn-reg {float(free_cfg['sinkhorn_reg']):g} "
            "--fixed-rounds 0,100,1000,5000 --free-rounds 0,1,3,5"
        ),
    }
    _atomic_json(output_dir / "provenance.json", provenance)
    return provenance


def dry_run_plan(
    *,
    config_path: Path,
    authority_dir: Path,
    output_dir: Path,
    max_workers: int | None,
    sinkhorn_reg: float = 0.05,
) -> dict[str, Any]:
    base = _load_yaml(config_path)
    authority_metrics = _load_json(authority_dir / "metrics.json")
    variant = resolve_variant_config(
        base,
        output_dir=output_dir.resolve(),
        max_workers=max_workers,
        sinkhorn_reg=sinkhorn_reg,
    )
    round_data = _authority_round_data(authority_dir, authority_metrics)
    authority_hashes = hash_authority(
        config_path=config_path,
        authority_dir=authority_dir,
    )
    return {
        "status": "dry_run",
        "claim_tier": CLAIM_TIER,
        "authority_aggregate_sha256": authority_hashes["aggregate_sha256"],
        "authority_file_count": authority_hashes["file_count"],
        "reused_baseline_artifact_count": len(_baseline_files(round_data)),
        "output_dir": str(output_dir),
        "num_agents": int(dict(variant["dataset"])["num_agents"]),
        "rounds": int(dict(variant["free_support"])["rounds"]),
        "solver": "sinkhorn",
        "sinkhorn_reg": float(dict(variant["free_support"])["sinkhorn_reg"]),
        "allow_emd_fallback": False,
        "evaluation_objective_solver": "emd",
        "max_workers": int(dict(variant["execution"])["num_workers"]),
        "estimated_sinkhorn_calls": int(dict(variant["dataset"])["num_agents"])
        * (2 * int(dict(variant["free_support"])["rounds"]) + 1),
        "estimated_exact_emd_evaluation_calls": int(
            dict(variant["dataset"])["num_agents"]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the MNIST free-support branch with Sinkhorn while reusing frozen fixed baselines."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--authority-dir", type=Path, default=DEFAULT_AUTHORITY_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--sinkhorn-reg", type=float, default=0.05)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config_path = args.config if args.config.is_absolute() else PROJECT_ROOT / args.config
    authority_dir = (
        args.authority_dir
        if args.authority_dir.is_absolute()
        else PROJECT_ROOT / args.authority_dir
    )
    output_dir = (
        args.output_dir if args.output_dir.is_absolute() else PROJECT_ROOT / args.output_dir
    )
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    if args.dry_run:
        result = dry_run_plan(
            config_path=config_path.resolve(),
            authority_dir=authority_dir.resolve(),
            output_dir=output_dir.resolve(),
            max_workers=args.max_workers,
            sinkhorn_reg=args.sinkhorn_reg,
        )
    else:
        result = run_variant(
            config_path=config_path,
            authority_dir=authority_dir,
            output_dir=output_dir,
            max_workers=args.max_workers,
            sinkhorn_reg=args.sinkhorn_reg,
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
