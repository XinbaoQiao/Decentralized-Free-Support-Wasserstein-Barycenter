"""Run the sharp-feature solver-only Sinkhorn variant.

The formal fixed-support and centralized payloads are frozen from the existing
10- and 1,024-agent authority metrics.  Only the decentralized ``free`` method
is recomputed, with ``free.solver`` changed from exact EMD to Sinkhorn.
Reported objectives remain exact discrete EMD2.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from threading import Lock
import time
from typing import Any, Mapping
import warnings

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_ROOT = PROJECT_ROOT / "scripts"
SRC_ROOT = PROJECT_ROOT / "src"
for search_root in (SCRIPTS_ROOT, SRC_ROOT):
    if str(search_root) not in sys.path:
        sys.path.insert(0, str(search_root))

import render_sharp_features_fixed_vs_free_from_metrics as sharp_renderer  # noqa: E402
import run_sharp_features_fixed_vs_free as sharp_runner  # noqa: E402
from decentralized_wb.graph import build_graph_topology  # noqa: E402
from decentralized_wb.metrics import consensus_residual as support_consensus_residual  # noqa: E402
from decentralized_wb.mixing import build_mixing_matrix  # noqa: E402
from decentralized_wb.ot_solver import (  # noqa: E402
    compute_ot_plan,
    get_ot_solver_audit,
    reset_ot_solver_audit,
)
from decentralized_wb.runner import InterpolateThenGossipRunner  # noqa: E402


SUPPORTED_SCALES = (10, 1024)
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "sinkhorn_paper_variant" / "sharp"
METRICS_FILENAME = "sharp_features_fixed_vs_free_metrics.json"
CONFIG_FILENAME = "resolved_config.yaml"
MANIFEST_FILENAME = "sharp_sinkhorn_free_manifest.json"
DEFAULT_SINKHORN_REG = 0.05
AUTHORITY_SINKHORN_REG = 0.05
# Backward-compatible public name used by the existing strict .05 tests.
EXPECTED_SINKHORN_REG = DEFAULT_SINKHORN_REG
EXPECTED_OBJECTIVE_SOLVER = "emd2"
SPECIALIZED_SINKHORN_METHOD = "sinkhorn_epsilon_scaling"
EXPECTED_NUMERIC_CONTRACT = {
    "method": SPECIALIZED_SINKHORN_METHOD,
    "numItermax": 1000,
    "stopThr": 1.0e-9,
    "dtype": "float64",
    "cost_metric": "sqeuclidean",
    "cost_scaling": "none",
    "marginal_tol": 1.0e-6,
}
THREAD_ENV = {
    "CUDA_VISIBLE_DEVICES": "",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}
BASE_ALLOWED_CONFIG_CHANGES = frozenset({"output_dir", "free.solver"})


class ExperimentContractError(RuntimeError):
    """Raised when source authority or a generated variant is not controlled."""


@contextmanager
def _sinkhorn_method_adapter(
    *,
    method: str = SPECIALIZED_SINKHORN_METHOD,
    sinkhorn_reg: float = DEFAULT_SINKHORN_REG,
) -> Any:
    """Scope a POT log-domain method override to this dedicated process.

    The project solver continues to own validation, audit scopes, marginal
    checks, convergence criteria, and fallback behavior.  This adapter changes
    only POT's internal Sinkhorn method selector.
    """

    selected_method = str(method)
    selected_reg = float(sinkhorn_reg)
    if not math.isfinite(selected_reg) or selected_reg <= 0.0:
        raise ExperimentContractError("sinkhorn_reg must be finite and positive")
    if selected_method not in {
        "sinkhorn_log",
        "sinkhorn_stabilized",
        "sinkhorn_epsilon_scaling",
    }:
        raise ExperimentContractError(f"unsupported sharp Sinkhorn adapter method: {selected_method}")
    original = sharp_runner.ot.sinkhorn
    lock = Lock()
    adapter_audit: dict[str, Any] = {
        "method": selected_method,
        "incoming_method": "sinkhorn",
        "calls": 0,
        "reg": selected_reg,
        "numItermax": 1000,
        "stopThr": 1.0e-9,
        "warmstart": None,
        "fallback_enabled": False,
        "cost_arguments_forwarded_unchanged": True,
        "dtype": "float64",
        "marginal_tol": 1.0e-6,
        "serialized_calls_for_warning_attribution": True,
        "pot_nonconvergence_warnings": 0,
        "calls_with_pot_nonconvergence_warnings": 0,
        "terminal_nonconverged_calls": 0,
        "max_terminal_error": None,
        "warning_classification": (
            "epsilon_continuation_inner_stage_budget_warnings_are_recorded; "
            "returned_outer_plan_must_still_pass_the_frozen_terminal_contract"
        ),
    }

    def stable_sinkhorn(*args: Any, **kwargs: Any) -> Any:
        incoming_method = str(kwargs.get("method", "sinkhorn"))
        if incoming_method != "sinkhorn":
            raise ExperimentContractError(
                f"sharp adapter expected incoming POT method=sinkhorn, got {incoming_method}"
            )
        if not math.isclose(float(kwargs.get("reg", -1.0)), selected_reg):
            raise ExperimentContractError(
                f"sharp adapter requires selected reg={selected_reg}"
            )
        if int(kwargs.get("numItermax", -1)) != 1000:
            raise ExperimentContractError("sharp adapter requires frozen numItermax=1000")
        if not math.isclose(float(kwargs.get("stopThr", -1.0)), 1.0e-9):
            raise ExperimentContractError("sharp adapter requires frozen stopThr=1e-9")
        if kwargs.get("warmstart") is not None:
            raise ExperimentContractError("sharp adapter requires frozen warmstart=None")
        if len(args) < 3 or any(np.asarray(value).dtype != np.dtype(np.float64) for value in args[:3]):
            raise ExperimentContractError("sharp adapter requires float64 weights and cost")
        with lock:
            adapted_kwargs = dict(kwargs)
            adapted_kwargs["method"] = selected_method
            adapter_audit["calls"] = int(adapter_audit["calls"]) + 1
            with warnings.catch_warnings(record=True) as observed:
                warnings.simplefilter("always")
                result = original(*args, **adapted_kwargs)
            messages = [str(item.message) for item in observed]
            nonconvergence_warnings = [
                message for message in messages if "did not converge" in message.lower()
            ]
            if nonconvergence_warnings:
                adapter_audit["pot_nonconvergence_warnings"] = (
                    int(adapter_audit["pot_nonconvergence_warnings"])
                    + len(nonconvergence_warnings)
                )
                adapter_audit["calls_with_pot_nonconvergence_warnings"] = (
                    int(adapter_audit["calls_with_pot_nonconvergence_warnings"]) + 1
                )
            if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
                log = result[1]
                errors = log.get("err", [])
                final_error = (
                    float(np.asarray(errors, dtype=np.float64).reshape(-1)[-1])
                    if np.size(errors)
                    else None
                )
                niter_value = log.get("niter")
                niter = int(niter_value) if isinstance(niter_value, (int, np.integer)) else None
                terminal_converged = bool(
                    final_error is not None
                    and math.isfinite(final_error)
                    and final_error < 1.0e-9
                    and niter is not None
                    and niter < 999
                )
                if not terminal_converged:
                    adapter_audit["terminal_nonconverged_calls"] = (
                        int(adapter_audit["terminal_nonconverged_calls"]) + 1
                    )
                if final_error is not None and math.isfinite(final_error):
                    previous_max = adapter_audit["max_terminal_error"]
                    adapter_audit["max_terminal_error"] = (
                        final_error
                        if previous_max is None
                        else max(float(previous_max), final_error)
                    )
            return result

    sharp_runner.ot.sinkhorn = stable_sinkhorn
    try:
        yield adapter_audit
    finally:
        sharp_runner.ot.sinkhorn = original


def _specialized_sinkhorn_audit(
    audit: Mapping[str, Any],
    adapter_audit: Mapping[str, Any],
) -> dict[str, Any]:
    decorated = deepcopy(dict(audit))
    numeric_contract = dict(decorated.get("numeric_contract", {}))
    numeric_contract["method"] = str(adapter_audit["method"])
    numeric_contract["method_adapter_scope"] = "sharp_variant_process_only"
    numeric_contract["effective_fallback_policy"] = "disabled"
    decorated["numeric_contract"] = numeric_contract
    decorated["specialized_adapter"] = deepcopy(dict(adapter_audit))
    return decorated


def _formal_call_location(*, call: int, num_agents: int) -> dict[str, int | str]:
    if int(call) <= 0 or int(num_agents) <= 0:
        raise ExperimentContractError("call and num_agents must be positive")
    block = (int(call) - 1) % (2 * int(num_agents))
    return {
        "round": (int(call) - 1) // (2 * int(num_agents)) + 1,
        "scope": "update_local_ot" if block < int(num_agents) else "round_diagnostic",
        "agent": block if block < int(num_agents) else block - int(num_agents),
        "call": int(call),
    }


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path.resolve())


def _authority_paths(scale: int) -> tuple[Path, Path]:
    if int(scale) not in SUPPORTED_SCALES:
        raise ExperimentContractError(f"unsupported scale: {scale}")
    stem = f"sharp_features_fixed_vs_free_formal_{int(scale)}"
    return (
        PROJECT_ROOT / "configs" / f"{stem}.yaml",
        PROJECT_ROOT / "outputs" / stem / METRICS_FILENAME,
    )


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ExperimentContractError(f"{_display_path(path)} must contain a JSON object")
    return payload


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ExperimentContractError(f"{_display_path(path)} must contain a YAML mapping")
    return payload


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_json(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _flatten(payload: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(payload, dict):
        flattened: dict[str, Any] = {}
        for key in sorted(payload):
            child = f"{prefix}.{key}" if prefix else str(key)
            flattened.update(_flatten(payload[key], child))
        return flattened
    if isinstance(payload, list):
        flattened = {}
        for index, value in enumerate(payload):
            flattened.update(_flatten(value, f"{prefix}[{index}]"))
        return flattened
    return {prefix: payload}


def controlled_config_diff(
    authority_config: Mapping[str, Any],
    variant_config: Mapping[str, Any],
    *,
    sinkhorn_reg: float = DEFAULT_SINKHORN_REG,
) -> dict[str, dict[str, Any]]:
    """Return the exact allowed diff or reject any additional change."""

    base = _flatten(dict(authority_config))
    variant = _flatten(dict(variant_config))
    changed = {
        path: {"authority": base.get(path, {"missing": True}), "variant": variant.get(path, {"missing": True})}
        for path in sorted(set(base) | set(variant))
        if base.get(path, {"missing": True}) != variant.get(path, {"missing": True})
    }
    selected_reg = float(sinkhorn_reg)
    if not math.isfinite(selected_reg) or selected_reg <= 0.0:
        raise ExperimentContractError("sinkhorn_reg must be finite and positive")
    allowed_changes = set(BASE_ALLOWED_CONFIG_CHANGES)
    authority_reg = float(dict(authority_config["free"])["sinkhorn_reg"])
    if not math.isclose(selected_reg, authority_reg):
        allowed_changes.add("free.sinkhorn_reg")
    unexpected = sorted(set(changed) - allowed_changes)
    if unexpected:
        raise ExperimentContractError(
            "solver-only config contains unexpected changes: " + ", ".join(unexpected)
        )
    solver_change = changed.get("free.solver")
    if solver_change != {"authority": "emd", "variant": "sinkhorn"}:
        raise ExperimentContractError(
            "expected exactly free.solver emd->sinkhorn; "
            f"observed {solver_change!r}"
        )
    expected_reg_change = (
        None
        if math.isclose(selected_reg, authority_reg)
        else {"authority": authority_reg, "variant": selected_reg}
    )
    if changed.get("free.sinkhorn_reg") != expected_reg_change:
        raise ExperimentContractError(
            "free.sinkhorn_reg diff does not match the selected Sinkhorn regularization"
        )
    return changed


def build_variant_config(
    authority_config: Mapping[str, Any],
    *,
    output_dir: Path,
    sinkhorn_reg: float = DEFAULT_SINKHORN_REG,
) -> dict[str, Any]:
    variant = deepcopy(dict(authority_config))
    variant["output_dir"] = _display_path(output_dir)
    variant["free"]["solver"] = "sinkhorn"
    variant["free"]["sinkhorn_reg"] = float(sinkhorn_reg)
    controlled_config_diff(
        authority_config,
        variant,
        sinkhorn_reg=sinkhorn_reg,
    )
    return variant


def _authority_artifact_payload(metrics: Mapping[str, Any]) -> dict[str, Any]:
    artifacts = dict(metrics.get("artifacts", {}))
    figure_artifacts = dict(metrics.get("figure_artifacts", {}))
    return {
        "fixed": {
            "method": deepcopy(dict(metrics["methods"])["fixed"]),
            "artifacts": {
                key: deepcopy(value)
                for key, value in artifacts.items()
                if key.startswith("fixed_")
            },
            "figure_artifacts": {
                key: deepcopy(value)
                for key, value in figure_artifacts.items()
                if key.startswith("fixed_")
            },
        },
        "centralized": {
            "method": deepcopy(dict(metrics["methods"])["centralized"]),
            "artifacts": {
                key: deepcopy(value)
                for key, value in artifacts.items()
                if key.startswith("centralized_")
            },
            "figure_artifacts": {
                key: deepcopy(value)
                for key, value in figure_artifacts.items()
                if key.startswith("centralized_")
            },
        },
    }


def authority_bindings(
    *,
    config_path: Path,
    metrics_path: Path,
    metrics: Mapping[str, Any],
) -> dict[str, Any]:
    payload = _authority_artifact_payload(metrics)
    return {
        "formal_config": {
            "path": _display_path(config_path),
            "sha256": _sha256_file(config_path),
            "size_bytes": int(config_path.stat().st_size),
        },
        "metrics": {
            "path": _display_path(metrics_path),
            "sha256": _sha256_file(metrics_path),
            "size_bytes": int(metrics_path.stat().st_size),
        },
        "fixed_payload_sha256": _sha256_json(payload["fixed"]),
        "centralized_payload_sha256": _sha256_json(payload["centralized"]),
    }


def validate_authority(scale: int) -> tuple[Path, Path, dict[str, Any], dict[str, Any]]:
    config_path, metrics_path = _authority_paths(scale)
    if not config_path.is_file() or not metrics_path.is_file():
        raise ExperimentContractError(f"missing formal authority for scale {scale}")
    raw_config = _load_yaml(config_path)
    resolved_config = sharp_runner._resolve_config(raw_config)
    metrics = _load_json(metrics_path)
    stored_resolved = metrics.get("resolved_config")
    if not isinstance(stored_resolved, dict):
        raise ExperimentContractError("authority metrics do not contain resolved_config")
    if (
        sharp_renderer._scientific_config(stored_resolved)
        != sharp_renderer._scientific_config(resolved_config)
    ):
        raise ExperimentContractError(
            f"scale {scale} formal config scientific fields no longer match authority metrics"
        )
    if int(dict(resolved_config["line"])["num_agents"]) != int(scale):
        raise ExperimentContractError(f"authority agent count does not equal scale {scale}")
    if str(dict(resolved_config["free"])["solver"]).lower() != "emd":
        raise ExperimentContractError("authority decentralized free solver must be EMD")
    if str(dict(resolved_config["centralized"])["solver"]).lower() != "emd":
        raise ExperimentContractError("centralized authority must remain EMD")
    if not math.isclose(
        float(dict(resolved_config["free"])["sinkhorn_reg"]),
        AUTHORITY_SINKHORN_REG,
    ):
        raise ExperimentContractError("authority free.sinkhorn_reg must remain 0.05")
    evaluation = dict(resolved_config["evaluation"])
    if str(evaluation["objective_solver"]).lower() != EXPECTED_OBJECTIVE_SOLVER:
        raise ExperimentContractError("evaluation.objective_solver must remain exact EMD2")
    if bool(evaluation["compute_sinkhorn_objective"]):
        raise ExperimentContractError("formal objective must not switch to Sinkhorn")
    if not {"fixed", "free", "centralized"}.issubset(dict(metrics.get("methods", {}))):
        raise ExperimentContractError("authority metrics are missing required method payloads")
    return config_path, metrics_path, resolved_config, metrics


def _validate_dataset_and_graph(
    config: Mapping[str, Any],
    authority_metrics: Mapping[str, Any],
) -> tuple[Any, np.ndarray]:
    dataset = sharp_runner._build_dataset(dict(config))
    if dataset.metadata != dict(authority_metrics["line"])["metadata"]:
        raise ExperimentContractError("rebuilt dataset metadata differs from authority")
    graph_cfg = dict(config["graph"])
    adjacency = build_graph_topology(
        len(dataset.train_measures),
        str(graph_cfg["topology"]),
        grid_shape=sharp_runner._optional_grid_shape(
            graph_cfg.get("grid_shape"),
            name="graph.grid_shape",
        ),
        edge_prob=graph_cfg.get("edge_prob"),
        seed=int(graph_cfg["seed"]),
    )
    authority_adjacency = np.asarray(dict(authority_metrics["graph"])["adjacency"], dtype=np.float64)
    if not np.array_equal(adjacency, authority_adjacency):
        raise ExperimentContractError("rebuilt graph adjacency differs from authority")
    mixing = build_mixing_matrix(adjacency, method=str(dict(config["mixing"])["method"]))
    authority_mixing = np.asarray(dict(authority_metrics["mixing"])["matrix"], dtype=np.float64)
    if not np.array_equal(mixing, authority_mixing):
        raise ExperimentContractError("rebuilt mixing matrix differs from authority")
    return dataset, mixing


def validate_sinkhorn_audit(
    audit: Mapping[str, Any],
    *,
    num_agents: int,
    rounds: int,
    sinkhorn_reg: float = DEFAULT_SINKHORN_REG,
) -> dict[str, Any]:
    expected_per_scope = int(num_agents) * int(rounds)
    scopes = dict(audit.get("scopes", {}))
    for scope_name in ("update_local_ot", "round_diagnostic"):
        scope = dict(scopes.get(scope_name, {}))
        expected_counts = {"emd": 0, "sinkhorn": expected_per_scope}
        if scope.get("solver_requested") != expected_counts:
            raise ExperimentContractError(f"{scope_name} requested solver counts are not strict Sinkhorn")
        if scope.get("effective_solver") != expected_counts:
            raise ExperimentContractError(f"{scope_name} effective solver counts are not strict Sinkhorn")
        if int(scope.get("sinkhorn_calls", -1)) != expected_per_scope:
            raise ExperimentContractError(f"{scope_name} Sinkhorn call count mismatch")
        if int(scope.get("converged_count", -1)) != expected_per_scope:
            raise ExperimentContractError(f"{scope_name} contains nonconverged Sinkhorn calls")
        if int(scope.get("nonconverged_count", -1)) != 0:
            raise ExperimentContractError(f"{scope_name} contains nonconverged Sinkhorn calls")
        if int(scope.get("fallback_count", -1)) != 0 or int(scope.get("emd_fallbacks", -1)) != 0:
            raise ExperimentContractError(f"{scope_name} contains forbidden EMD fallback")
    for scope_name in ("exact_emd_evaluation", "unspecified"):
        scope = dict(scopes.get(scope_name, {}))
        if any(int(value) != 0 for value in dict(scope.get("solver_requested", {})).values()):
            raise ExperimentContractError(f"{scope_name} contains unexpected solver calls")
        if any(int(value) != 0 for value in dict(scope.get("effective_solver", {})).values()):
            raise ExperimentContractError(f"{scope_name} contains unexpected effective solver calls")
    aggregate_expected = 2 * expected_per_scope
    if dict(audit.get("solver_requested", {})) != {"emd": 0, "sinkhorn": aggregate_expected}:
        raise ExperimentContractError("aggregate requested solver counts are not strict Sinkhorn")
    if dict(audit.get("effective_solver", {})) != {"emd": 0, "sinkhorn": aggregate_expected}:
        raise ExperimentContractError("aggregate effective solver counts are not strict Sinkhorn")
    if int(audit.get("converged_count", -1)) != aggregate_expected:
        raise ExperimentContractError("aggregate Sinkhorn convergence count mismatch")
    if int(audit.get("nonconverged_count", -1)) != 0:
        raise ExperimentContractError("aggregate contains nonconverged Sinkhorn calls")
    if int(audit.get("fallback_count", -1)) != 0 or int(audit.get("emd_fallbacks", -1)) != 0:
        raise ExperimentContractError("aggregate contains forbidden EMD fallback")
    numeric_contract = dict(audit.get("numeric_contract", {}))
    if numeric_contract.get("method") != SPECIALIZED_SINKHORN_METHOD:
        raise ExperimentContractError(
            f"numeric audit must record method={SPECIALIZED_SINKHORN_METHOD}"
        )
    if numeric_contract.get("effective_fallback_policy") != "disabled":
        raise ExperimentContractError("numeric audit must record fallback disabled")
    for key, expected in EXPECTED_NUMERIC_CONTRACT.items():
        actual = numeric_contract.get(key)
        if isinstance(expected, float):
            if not isinstance(actual, (int, float)) or not math.isclose(float(actual), expected):
                raise ExperimentContractError(f"numeric audit changed frozen {key}")
        elif actual != expected:
            raise ExperimentContractError(f"numeric audit changed frozen {key}")
    adapter = dict(audit.get("specialized_adapter", {}))
    if adapter.get("method") != SPECIALIZED_SINKHORN_METHOD:
        raise ExperimentContractError(
            f"specialized adapter audit is missing {SPECIALIZED_SINKHORN_METHOD}"
        )
    if int(adapter.get("calls", -1)) != aggregate_expected:
        raise ExperimentContractError("specialized adapter call count mismatch")
    if adapter.get("fallback_enabled") is not False:
        raise ExperimentContractError("specialized adapter must record fallback disabled")
    if not math.isclose(float(adapter.get("reg", -1.0)), float(sinkhorn_reg)):
        raise ExperimentContractError("specialized adapter regularization mismatch")
    if int(adapter.get("terminal_nonconverged_calls", -1)) != 0:
        raise ExperimentContractError("specialized adapter recorded terminal nonconvergence")
    warning_count = int(adapter.get("pot_nonconvergence_warnings", -1))
    warning_calls = int(adapter.get("calls_with_pot_nonconvergence_warnings", -1))
    if warning_count < 0 or warning_calls < 0 or warning_calls > aggregate_expected:
        raise ExperimentContractError("specialized adapter warning audit is invalid")
    if warning_count and not str(adapter.get("warning_classification", "")).strip():
        raise ExperimentContractError("POT nonconvergence warnings were not classified")
    if adapter.get("cost_arguments_forwarded_unchanged") is not True:
        raise ExperimentContractError("specialized adapter changed cost arguments")
    if adapter.get("dtype") != "float64" or not math.isclose(
        float(adapter.get("marginal_tol", -1.0)),
        1.0e-6,
    ):
        raise ExperimentContractError("specialized adapter changed dtype or marginal tolerance")
    return {
        "expected_per_scope": expected_per_scope,
        "expected_total": aggregate_expected,
        "status": "all_sinkhorn_calls_converged_without_fallback",
    }


def validate_exact_emd_objective(objective: Mapping[str, Any]) -> None:
    evaluator = dict(objective.get("evaluator", {}))
    if str(evaluator.get("objective_solver", "")).lower() != EXPECTED_OBJECTIVE_SOLVER:
        raise ExperimentContractError("free objective evaluator is not exact EMD2")
    if evaluator.get("exact_discrete_measures") is not True:
        raise ExperimentContractError("free objective is not marked exact over discrete measures")
    if evaluator.get("rendering_used") is not False:
        raise ExperimentContractError("free objective must not use rendering")
    for field in ("train_emd", "eval_emd"):
        value = float(objective.get(field, float("nan")))
        if not math.isfinite(value) or value < 0.0:
            raise ExperimentContractError(f"free objective {field} is invalid")


def run_free_variant(
    *,
    config: Mapping[str, Any],
    authority_metrics: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], Any, np.ndarray]:
    dataset, mixing = _validate_dataset_and_graph(config, authority_metrics)
    domain = sharp_runner._domain_for_grid(dict(config), dataset)
    initial_support = sharp_runner._initial_free_support(dict(config), domain)
    stored_initial = np.asarray(
        dict(authority_metrics["artifacts"])["free_initial_support"],
        dtype=np.float64,
    )
    if not np.array_equal(initial_support, stored_initial):
        raise ExperimentContractError("free initialization differs from authority")

    free_cfg = dict(config["free"])
    execution_cfg = dict(config["execution"])
    selected_reg = float(free_cfg["sinkhorn_reg"])
    with _sinkhorn_method_adapter(sinkhorn_reg=selected_reg) as adapter_audit:
        reset_ot_solver_audit()
        runner = InterpolateThenGossipRunner(
            measures=dataset.train_measures,
            initial_support=initial_support,
            mixing_matrix=mixing,
            gossip_steps=int(dict(config["mixing"])["gossip_steps"]),
            rounds=int(free_cfg["rounds"]),
            eta=float(free_cfg["eta"]),
            solver="sinkhorn",
            sinkhorn_reg=float(free_cfg["sinkhorn_reg"]),
            algorithm_variant=str(free_cfg["algorithm_variant"]),
            num_workers=int(execution_cfg["num_workers"]),
            compute_gossip_equivalence=bool(execution_cfg["compute_gossip_equivalence"]),
            allow_emd_fallback=False,
        )
        try:
            free_run = sharp_runner._run_free_support_with_snapshot(
                runner,
                display_round=int(dict(config["visualization"])["display_rounds"]["free"]),
            )
        except FloatingPointError as exc:
            call = int(adapter_audit["calls"])
            agents = len(dataset.train_measures)
            location = _formal_call_location(call=call, num_agents=agents)
            raise ExperimentContractError(
                "strict Sinkhorn failure at "
                f"scale={agents}, round={location['round']}, scope={location['scope']}, "
                f"agent={location['agent']}, call={location['call']}: {exc}"
            ) from exc
        audit = _specialized_sinkhorn_audit(get_ot_solver_audit(), adapter_audit)
    validate_sinkhorn_audit(
        audit,
        num_agents=len(dataset.train_measures),
        rounds=int(free_cfg["rounds"]),
        sinkhorn_reg=selected_reg,
    )
    return free_run, audit, dataset, initial_support


def merge_metrics(
    *,
    authority_metrics: Mapping[str, Any],
    authority_config: Mapping[str, Any],
    variant_config: Mapping[str, Any],
    free_run: Mapping[str, Any],
    audit: Mapping[str, Any],
    dataset: Any,
    initial_support: np.ndarray,
    bindings: Mapping[str, Any],
) -> dict[str, Any]:
    merged = deepcopy(dict(authority_metrics))
    before_payload = _authority_artifact_payload(authority_metrics)
    free_cfg = dict(variant_config["free"])
    evaluation = dict(variant_config["evaluation"])
    execution = dict(variant_config["execution"])
    support = np.asarray(free_run["final_support"], dtype=np.float64)
    weights = sharp_runner._simplex_normalize(np.asarray(free_run["final_weights"], dtype=np.float64))
    display_support = np.asarray(free_run["display_support"], dtype=np.float64)
    display_weights = sharp_runner._simplex_normalize(
        np.asarray(free_run["display_weights"], dtype=np.float64)
    )
    objective = sharp_runner._objective_payload(
        support=support,
        weights=weights,
        dataset=dataset,
        sinkhorn_reg=float(evaluation["sinkhorn_reg"]),
        compute_sinkhorn=bool(evaluation["compute_sinkhorn_objective"]),
        emd_num_iter_max=int(evaluation["emd_num_iter_max"]),
        emd_num_threads=evaluation["emd_num_threads"],
        marginal_tol=float(evaluation["marginal_tol"]),
        num_workers=int(execution["num_workers"]),
    )
    validate_exact_emd_objective(objective)

    authority_free = deepcopy(dict(dict(authority_metrics["methods"])["free"]))
    authority_free.update(
        {
            "params": deepcopy(free_cfg),
            "final_round": int(free_run["final_round_idx"]),
            "display_round": int(free_run["display_round"]),
            "round_results_retained": int(free_run["round_results_retained"]),
            "runtime": {"seconds": float(free_run["runtime_seconds"])},
            "objective": objective,
            "consensus_residual": float(
                dict(free_run["last_metrics"]).get(
                    "consensus_residual",
                    support_consensus_residual(np.asarray(free_run["final_node_supports"], dtype=np.float64)),
                )
            ),
            "mobility": sharp_runner.mobility_metrics(initial_support, support),
            "quality": sharp_runner._line_quality_payload(
                support=support,
                weights=weights,
                dataset=dataset,
            ),
            "solver_audit": deepcopy(dict(audit)),
        }
    )
    merged["methods"]["free"] = authority_free
    merged["resolved_config"] = deepcopy(dict(variant_config))

    merged["artifacts"].update(
        {
            "free_initial_support": initial_support.astype(float).tolist(),
            "free_support": support.astype(float).tolist(),
            "free_weights": weights.astype(float).tolist(),
        }
    )
    display_round = int(free_run["display_round"])
    merged["figure_artifacts"].update(
        {
            "free_initial_support": initial_support.astype(float).tolist(),
            "free_support": display_support.astype(float).tolist(),
            "free_weights": display_weights.astype(float).tolist(),
            "free_round": display_round,
            f"free_support_round{display_round}": display_support.astype(float).tolist(),
            f"free_weights_round{display_round}": display_weights.astype(float).tolist(),
        }
    )
    merged["variant_provenance"] = {
        "schema_version": 1,
        "created_at": _utc_now(),
        "claim_tier": "reproduction-variant",
        "requested_change": "decentralized_free_solver_emd_to_sinkhorn",
        "variant_solver_sinkhorn_reg": float(free_cfg["sinkhorn_reg"]),
        "scientific_config_diff": controlled_config_diff(
            authority_config,
            variant_config,
            sinkhorn_reg=float(free_cfg["sinkhorn_reg"]),
        ),
        "authority_bindings": deepcopy(dict(bindings)),
        "authority_payload_preservation": {
            "fixed": "canonical_json_equal",
            "centralized": "canonical_json_equal",
        },
        "evaluation_contract": {
            "objective_solver": EXPECTED_OBJECTIVE_SOLVER,
            "exact_discrete_measures": True,
            "compute_sinkhorn_objective": bool(
                evaluation["compute_sinkhorn_objective"]
            ),
            "sinkhorn_reg": float(evaluation["sinkhorn_reg"]),
            "sinkhorn_reg_status": "dormant",
        },
        "sinkhorn_audit": deepcopy(dict(audit)),
        "runtime_environment": dict(THREAD_ENV),
    }
    after_payload = _authority_artifact_payload(merged)
    if before_payload != after_payload:
        raise ExperimentContractError("fixed or centralized authority payload changed during merge")
    if _sha256_json(after_payload["fixed"]) != str(bindings["fixed_payload_sha256"]):
        raise ExperimentContractError("fixed payload hash no longer matches authority binding")
    if _sha256_json(after_payload["centralized"]) != str(bindings["centralized_payload_sha256"]):
        raise ExperimentContractError("centralized payload hash no longer matches authority binding")
    return merged


def validate_renderer_contract(
    *,
    metrics: Mapping[str, Any],
    config: Mapping[str, Any],
    scale: int,
) -> dict[str, Any]:
    old_count = sharp_renderer.EXPECTED_AGENT_COUNT
    old_indices = sharp_renderer.DISPLAYED_INPUT_INDICES
    try:
        sharp_renderer.EXPECTED_AGENT_COUNT = int(scale)
        sharp_renderer.DISPLAYED_INPUT_INDICES = tuple(range(int(scale)))
        resolved, render_config = sharp_renderer._validate_config_contract(
            formal_config=dict(config),
            source_metrics=dict(metrics),
        )
        dataset, stored_endpoints, displayed_endpoints = sharp_renderer._rebuild_and_validate_dataset(
            render_config=render_config,
            source_metrics=dict(metrics),
        )
        state = sharp_renderer._render_state(dict(metrics), render_config)
    finally:
        sharp_renderer.EXPECTED_AGENT_COUNT = old_count
        sharp_renderer.DISPLAYED_INPUT_INDICES = old_indices
    return {
        "resolved_config": resolved,
        "render_config": render_config,
        "dataset": dataset,
        "stored_endpoints": stored_endpoints,
        "displayed_endpoints": displayed_endpoints,
        "state": state,
    }


def _render(
    *,
    output_dir: Path,
    metrics: Mapping[str, Any],
    renderer_contract: Mapping[str, Any],
) -> dict[str, Path]:
    state = dict(renderer_contract["state"])
    paths = {
        "png": output_dir / "sharp_features_fixed_vs_free.png",
        "pdf": output_dir / "sharp_features_fixed_vs_free.pdf",
        "latex_overlay": output_dir / "sharp_features_fixed_vs_free_linked_figure.tex",
    }
    sharp_runner._save_figure(
        output_dir=output_dir,
        dataset=renderer_contract["dataset"],
        domain=state["domain"],
        fixed_grid_shape=state["fixed_grid_shape"],
        fixed_support=state["fixed_support"],
        fixed_weights=state["fixed_weights"],
        free_initial_support=state["free_initial_support"],
        free_support=state["free_support"],
        free_weights=state["free_weights"],
        centralized_initial_support=state["centralized_initial_support"],
        centralized_support=state["centralized_support"],
        centralized_weights=state["centralized_weights"],
        config=dict(renderer_contract["render_config"]),
        metrics=dict(metrics),
    )
    for path in paths.values():
        if not path.is_file() or path.stat().st_size <= 0:
            raise ExperimentContractError(f"renderer did not produce {_display_path(path)}")
    return paths


def _resource_estimate(scale: int, resolved_config: Mapping[str, Any]) -> dict[str, Any]:
    free = dict(resolved_config["free"])
    line = dict(resolved_config["line"])
    calls = 2 * int(scale) * int(free["rounds"])
    peak_cost_entries = (
        int(free["num_atoms"])
        * int(line["local_support_size_eval"])
    )
    return {
        "device": "cpu_only",
        "configured_num_workers": int(dict(resolved_config["execution"])["num_workers"]),
        "effective_sinkhorn_call_concurrency": 1,
        "serialization_reason": "per_call_POT_warning_attribution_and_strict_audit",
        "ot_threads_per_worker": 1,
        "estimated_sinkhorn_calls": calls,
        "estimated_peak_parallel_cost_matrix_entries": peak_cost_entries,
        "estimated_peak_parallel_cost_matrix_bytes": 8 * peak_cost_entries,
        "formal_runtime_reference": (
            "tens_of_minutes; scale10 full validation required before scale1024"
            if int(scale) == 1024
            else "approximately_one_minute"
        ),
    }


def _representative_agent_indices(
    *,
    initial_support: np.ndarray,
    dataset: Any,
    max_samples: int = 16,
) -> list[int]:
    count = len(dataset.train_measures)
    if count <= int(max_samples):
        return list(range(count))
    severity = np.asarray(
        [
            float(
                np.max(
                    sharp_runner.ot.dist(
                        initial_support,
                        measure.support,
                        metric="sqeuclidean",
                    )
                )
            )
            for measure in dataset.train_measures
        ],
        dtype=np.float64,
    )
    ranked = np.argsort(severity, kind="stable")
    quantiles = np.linspace(0, count - 1, num=max_samples, dtype=np.int64)
    selected = {0, 1, count - 1}
    selected.update(int(ranked[index]) for index in quantiles)
    if len(selected) > int(max_samples):
        mandatory = [0, 1, count - 1]
        remaining = [index for index in sorted(selected) if index not in mandatory]
        selected = set(mandatory + remaining[: int(max_samples) - len(mandatory)])
    return sorted(selected)


def formal_initial_sinkhorn_preflight(
    *,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Probe risk-stratified formal initial couplings without starting a run."""

    dataset = sharp_runner._build_dataset(dict(config))
    domain = sharp_runner._domain_for_grid(dict(config), dataset)
    initial_support = sharp_runner._initial_free_support(dict(config), domain)
    weights = np.full(
        initial_support.shape[0],
        1.0 / float(initial_support.shape[0]),
        dtype=np.float64,
    )
    sampled_indices = _representative_agent_indices(
        initial_support=initial_support,
        dataset=dataset,
    )
    failed_agent: int | None = None
    try:
        selected_reg = float(dict(config["free"])["sinkhorn_reg"])
        with _sinkhorn_method_adapter(sinkhorn_reg=selected_reg) as adapter_audit:
            reset_ot_solver_audit()
            for agent_index in sampled_indices:
                failed_agent = int(agent_index)
                compute_ot_plan(
                    initial_support,
                    weights,
                    dataset.train_measures[agent_index],
                    solver="sinkhorn",
                    sinkhorn_reg=float(dict(config["free"])["sinkhorn_reg"]),
                    audit_scope="update_local_ot",
                    allow_emd_fallback=False,
                )
            audit = _specialized_sinkhorn_audit(get_ot_solver_audit(), adapter_audit)
    except (FloatingPointError, ValueError) as exc:
        scope = dict(get_ot_solver_audit()["scopes"]["update_local_ot"])
        return {
            "status": "blocked",
            "reason": f"{type(exc).__name__}: {exc}",
            "formal_execution_started": False,
            "probe": "risk_stratified_initial_update_couplings",
            "failed_agent": failed_agent,
            "sampled_agent_indices": sampled_indices,
            "emd_fallbacks": int(scope.get("emd_fallbacks", -1)),
            "nonconverged_count": int(scope.get("nonconverged_count", -1)),
        }
    scope = dict(audit["scopes"]["update_local_ot"])
    adapter = dict(audit["specialized_adapter"])
    sample_count = len(sampled_indices)
    if (
        scope.get("effective_solver") != {"emd": 0, "sinkhorn": sample_count}
        or int(scope.get("nonconverged_count", -1)) != 0
        or int(scope.get("emd_fallbacks", -1)) != 0
        or adapter.get("method") != SPECIALIZED_SINKHORN_METHOD
        or int(adapter.get("calls", -1)) != sample_count
        or int(adapter.get("terminal_nonconverged_calls", -1)) != 0
    ):
        return {
            "status": "blocked",
            "reason": "representative couplings did not satisfy strict Sinkhorn audit",
            "formal_execution_started": False,
            "probe": "risk_stratified_initial_update_couplings",
            "sampled_agent_indices": sampled_indices,
            "emd_fallbacks": int(scope.get("emd_fallbacks", -1)),
            "nonconverged_count": int(scope.get("nonconverged_count", -1)),
        }
    return {
        "status": "passed",
        "probe": "risk_stratified_initial_update_couplings",
        "method": SPECIALIZED_SINKHORN_METHOD,
        "sampled_agent_indices": sampled_indices,
        "sample_count": sample_count,
        "emd_fallbacks": 0,
        "nonconverged_count": 0,
        "pot_nonconvergence_warnings": int(adapter["pot_nonconvergence_warnings"]),
        "calls_with_pot_nonconvergence_warnings": int(
            adapter["calls_with_pot_nonconvergence_warnings"]
        ),
        "terminal_nonconverged_calls": 0,
    }


def plan_scale(
    scale: int,
    output_root: Path,
    *,
    sinkhorn_reg: float = DEFAULT_SINKHORN_REG,
) -> dict[str, Any]:
    config_path, metrics_path, resolved_config, metrics = validate_authority(scale)
    output_dir = output_root / str(int(scale))
    variant_config = build_variant_config(
        resolved_config,
        output_dir=output_dir,
        sinkhorn_reg=sinkhorn_reg,
    )
    numeric_preflight = formal_initial_sinkhorn_preflight(config=variant_config)
    return {
        "scale": int(scale),
        "status": (
            "ready"
            if numeric_preflight["status"] == "passed"
            else "blocked_numeric_preflight"
        ),
        "authority_config": _display_path(config_path),
        "authority_metrics": _display_path(metrics_path),
        "authority_metrics_sha256": _sha256_file(metrics_path),
        "output_dir": _display_path(output_dir),
        "scientific_config_diff": controlled_config_diff(
            resolved_config,
            variant_config,
            sinkhorn_reg=sinkhorn_reg,
        ),
        "authority_payload_hashes": {
            key: value
            for key, value in authority_bindings(
                config_path=config_path,
                metrics_path=metrics_path,
                metrics=metrics,
            ).items()
            if key.endswith("_sha256")
        },
        "evaluation_contract": {
            "objective_solver": EXPECTED_OBJECTIVE_SOLVER,
            "compute_sinkhorn_objective": bool(
                dict(variant_config["evaluation"])[
                    "compute_sinkhorn_objective"
                ]
            ),
            "sinkhorn_reg": float(
                dict(variant_config["evaluation"])["sinkhorn_reg"]
            ),
            "sinkhorn_reg_status": "dormant",
        },
        "variant_solver_sinkhorn_reg": float(sinkhorn_reg),
        "numeric_preflight": numeric_preflight,
        "resource_estimate": _resource_estimate(scale, resolved_config),
    }


def run_scale(
    scale: int,
    output_root: Path,
    *,
    sinkhorn_reg: float = DEFAULT_SINKHORN_REG,
) -> dict[str, Any]:
    config_path, metrics_path, resolved_config, authority_metrics = validate_authority(scale)
    output_dir = output_root / str(int(scale))
    variant_config = build_variant_config(
        resolved_config,
        output_dir=output_dir,
        sinkhorn_reg=sinkhorn_reg,
    )
    numeric_preflight = formal_initial_sinkhorn_preflight(config=variant_config)
    if numeric_preflight["status"] != "passed":
        raise ExperimentContractError(
            f"scale {scale} formal Sinkhorn run blocked before output creation: "
            f"{numeric_preflight['reason']}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    bindings = authority_bindings(
        config_path=config_path,
        metrics_path=metrics_path,
        metrics=authority_metrics,
    )
    start = time.perf_counter()
    free_run, audit, dataset, initial_support = run_free_variant(
        config=variant_config,
        authority_metrics=authority_metrics,
    )
    merged = merge_metrics(
        authority_metrics=authority_metrics,
        authority_config=resolved_config,
        variant_config=variant_config,
        free_run=free_run,
        audit=audit,
        dataset=dataset,
        initial_support=initial_support,
        bindings=bindings,
    )
    renderer_contract = validate_renderer_contract(
        metrics=merged,
        config=variant_config,
        scale=scale,
    )
    config_output = output_dir / CONFIG_FILENAME
    config_output.write_text(
        yaml.safe_dump(sharp_runner._jsonable(variant_config), sort_keys=False),
        encoding="utf-8",
    )
    metrics_output = output_dir / METRICS_FILENAME
    _atomic_write_json(metrics_output, sharp_runner._jsonable(merged))
    rendered = _render(
        output_dir=output_dir,
        metrics=merged,
        renderer_contract=renderer_contract,
    )
    manifest = {
        "schema_version": 1,
        "created_at": _utc_now(),
        "status": "complete",
        "scale": int(scale),
        "claim_tier": "reproduction-variant",
        "variant_solver_sinkhorn_reg": float(sinkhorn_reg),
        "authority_bindings": bindings,
        "scientific_config_diff": controlled_config_diff(
            resolved_config,
            variant_config,
            sinkhorn_reg=sinkhorn_reg,
        ),
        "sinkhorn_audit_status": validate_sinkhorn_audit(
            audit,
            num_agents=int(scale),
            rounds=int(dict(variant_config["free"])["rounds"]),
            sinkhorn_reg=sinkhorn_reg,
        ),
        "evaluation_contract": {
            "objective_solver": EXPECTED_OBJECTIVE_SOLVER,
            "exact_discrete_measures": True,
            "compute_sinkhorn_objective": bool(
                dict(variant_config["evaluation"])[
                    "compute_sinkhorn_objective"
                ]
            ),
            "sinkhorn_reg": float(
                dict(variant_config["evaluation"])["sinkhorn_reg"]
            ),
            "sinkhorn_reg_status": "dormant",
        },
        "runtime_seconds": float(time.perf_counter() - start),
        "outputs": {
            "metrics": _display_path(metrics_output),
            "resolved_config": _display_path(config_output),
            **{name: _display_path(path) for name, path in rendered.items()},
        },
    }
    for path_key in ("metrics", "resolved_config", *rendered):
        path = (
            metrics_output
            if path_key == "metrics"
            else config_output
            if path_key == "resolved_config"
            else rendered[path_key]
        )
        manifest["outputs"][f"{path_key}_sha256"] = _sha256_file(path)
    manifest_path = output_dir / MANIFEST_FILENAME
    _atomic_write_json(manifest_path, manifest)
    return manifest


def _selected_scales(value: str) -> tuple[int, ...]:
    return SUPPORTED_SCALES if value == "both" else (int(value),)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Strict sharp-feature solver-only variant: reuse fixed/centralized authority "
            "and rerun only decentralized free support with Sinkhorn."
        )
    )
    parser.add_argument("--scale", choices=("10", "1024", "both"), default="both")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--sinkhorn-reg",
        type=float,
        default=DEFAULT_SINKHORN_REG,
        help="Positive Sinkhorn regularization; defaults to the historical 0.05 variant.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    output_root = args.output_dir.resolve()
    scales = _selected_scales(args.scale)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "dry_run",
                    "formal_execution_started": False,
                    "thread_environment": THREAD_ENV,
                    "jobs": [
                        plan_scale(
                            scale,
                            output_root,
                            sinkhorn_reg=args.sinkhorn_reg,
                        )
                        for scale in scales
                    ],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    previous_env = {key: os.environ.get(key) for key in THREAD_ENV}
    os.environ.update(THREAD_ENV)
    try:
        manifests = [
            run_scale(
                scale,
                output_root,
                sinkhorn_reg=args.sinkhorn_reg,
            )
            for scale in scales
        ]
    finally:
        for key, value in previous_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    print(json.dumps({"status": "complete", "runs": manifests}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
