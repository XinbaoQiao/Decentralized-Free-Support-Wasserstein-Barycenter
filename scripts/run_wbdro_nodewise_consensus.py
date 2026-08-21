from __future__ import annotations

import argparse
import copy
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib.util
from importlib import metadata as importlib_metadata
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ttest_rel, wilcoxon
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_SRC = PROJECT_ROOT / "src"
if str(PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC))

from decentralized_wb.least_squares_dro import (  # noqa: E402
    CentralizedWDROResult,
    CooperativeDROResult,
    LeastSquaresDROConfig,
    generate_seed_data,
    ieee_augmented_ring_mixing,
    json_ready,
    validation_loss,
)
from decentralized_wb.least_squares_wbdro import (  # noqa: E402
    ITGBarycenterResult,
    NodewiseProtocolConfig,
    NodewiseProtocolResult,
    run_seed_nodewise_protocol,
)


COOPERATIVE_METHOD = "cooperative_dro"
DEC_WBDRO_METHOD = "dec_wbdro"
METHOD_ORDER = (COOPERATIVE_METHOD, DEC_WBDRO_METHOD)
METHOD_LABELS = {
    COOPERATIVE_METHOD: "Cooperative-DRO",
    DEC_WBDRO_METHOD: "Dec-WBDRO",
}
METHOD_STYLES = {
    COOPERATIVE_METHOD: {
        "color": "#2F5D8A",
        "linestyle": "-",
        "marker": "o",
    },
    DEC_WBDRO_METHOD: {
        "color": "#B23A48",
        "linestyle": "--",
        "marker": "s",
    },
}

PAPER_SETTING_SEEDS = tuple(range(2026, 2056))
FROZEN_WBDRO_GOSSIP_PATH = (
    PROJECT_ROOT / "configs" / "references" / "wbdro_frozen_gossip.py"
)
PAPER_SETTING_EDGES_ONE_BASED = (
    (1, 4),
    (2, 5),
    (3, 7),
    (6, 10),
)
THREAD_ENVIRONMENT_KEYS = (
    "CUDA_VISIBLE_DEVICES",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError("config must be a YAML mapping")
    return payload


def _matching_value(
    left: dict[str, Any],
    right: dict[str, Any],
    key: str,
) -> Any:
    if key not in left or key not in right:
        raise ValueError(f"both Cooperative-DRO and downstream WDRO must define {key}")
    if left[key] != right[key]:
        raise ValueError(f"Cooperative-DRO and downstream WDRO must share {key}")
    return left[key]


def _protocol_config(raw: dict[str, Any]) -> NodewiseProtocolConfig:
    if str(raw.get("experiment")) != "wbdro_nodewise_consensus":
        raise ValueError("unexpected experiment name")
    data = dict(raw["data"])
    cooperative = dict(raw["cooperative_dro"])
    downstream = dict(raw["downstream_wdro"])
    barycenter = dict(raw["decentralized_barycenter"])
    graph = dict(raw["graph"])
    if int(cooperative.get("consensus_steps", 1)) != 1:
        raise ValueError("the frozen paper-setting protocol requires one Cooperative-DRO mixing step")
    if str(barycenter.get("ot_solver")) != "emd":
        raise ValueError("the frozen paper-setting protocol requires exact EMD")
    if str(barycenter.get("feature_scaling")) != "standardize_for_ot":
        raise ValueError("the frozen paper-setting protocol requires OT standardization")
    if str(barycenter.get("initialization")) != "seeded_pooled_samples":
        raise ValueError("the frozen paper-setting protocol requires seeded pooled initialization")
    if int(barycenter.get("initialization_seed_offset", 97_531)) != 97_531:
        raise ValueError("the frozen pooled-initialization seed offset is 97531")
    if str(graph.get("mixing")) != "self_loop_row_normalized":
        raise ValueError("the IEEE compatibility adapter requires self-loop row-normalized mixing")
    shared_keys = (
        "wasserstein_radius",
        "minimum_iterations",
        "objective_increment_tolerance",
        "gradient_step_lambda",
        "lambda_margin",
        "gradient_clip_norm",
    )
    for key in shared_keys:
        _matching_value(cooperative, downstream, key)

    dro = LeastSquaresDROConfig(
        agent_count=int(data["agent_count"]),
        samples_per_agent=int(data["samples_per_agent"]),
        validation_samples=int(data["validation_samples"]),
        feature_dim=int(data["feature_dim"]),
        true_beta=tuple(float(value) for value in data["true_beta"]),
        true_intercept=float(data["true_intercept"]),
        noise_low=float(data["noise_low"]),
        noise_high=float(data["noise_high"]),
        epsilon=float(cooperative["wasserstein_radius"]),
        cooperative_alpha_x=float(cooperative["gradient_step_x"]),
        alpha_lambda=float(cooperative["gradient_step_lambda"]),
        cooperative_max_iterations=int(cooperative["max_iterations"]),
        wdro_alpha_x=float(downstream["gradient_step_x"]),
        wdro_max_iterations=int(downstream["max_iterations"]),
        min_iterations=int(cooperative["minimum_iterations"]),
        objective_increment_tolerance=float(
            cooperative["objective_increment_tolerance"]
        ),
        lambda_margin=float(cooperative["lambda_margin"]),
        gradient_clip_norm=float(cooperative["gradient_clip_norm"]),
        init_x_low=float(cooperative["init_x_low"]),
        init_x_high=float(cooperative["init_x_high"]),
        init_lambda_low=float(cooperative["init_lambda_low"]),
        init_lambda_high=float(cooperative["init_lambda_high"]),
    )
    additional_edges = tuple(
        (int(left) - 1, int(right) - 1)
        for left, right in graph.get("additional_edges", [])
    )
    return NodewiseProtocolConfig(
        dro=dro,
        support_size=int(barycenter["support_size"]),
        barycenter_eta=float(barycenter["step_size"]),
        gossip_steps=int(barycenter["gossip_steps"]),
        barycenter_max_iterations=int(barycenter["max_iterations"]),
        barycenter_objective_relative_tolerance=float(
            barycenter["objective_relative_delta_tolerance"]
        ),
        support_consensus_diagnostic_tolerance=float(
            barycenter["support_consensus_diagnostic_tolerance"]
        ),
        additional_edges=additional_edges,
    )


def _require_exact(observed: Any, expected: Any, field: str) -> None:
    if observed != expected:
        raise ValueError(
            f"paper-setting field {field} must be {expected!r}, got {observed!r}"
        )


def _validate_claim_contract(
    raw: dict[str, Any],
    config: NodewiseProtocolConfig,
    seeds: list[int],
) -> None:
    """Prevent a drifted configuration from retaining a formal claim label."""

    claim_tier = str(raw.get("claim_tier"))
    if claim_tier == "proxy-diagnostic":
        return
    _require_exact(claim_tier, "controlled-baseline", "claim_tier")
    _require_exact(
        str(raw.get("protocol_fidelity")),
        "paper-setting",
        "protocol_fidelity",
    )
    _require_exact(
        str(raw.get("evaluation_scope")),
        "appendix_nodewise_diagnostic",
        "evaluation_scope",
    )
    _require_exact(
        str(raw.get("figure_basename")),
        "wbdro_nodewise_consensus",
        "figure_basename",
    )
    _require_exact(tuple(seeds), PAPER_SETTING_SEEDS, "seeds")

    dro = config.dro
    exact_dro_fields = {
        "agent_count": (dro.agent_count, 10),
        "samples_per_agent": (dro.samples_per_agent, 30),
        "validation_samples": (dro.validation_samples, 10_000),
        "feature_dim": (dro.feature_dim, 4),
        "true_beta": (dro.true_beta, (1.0, 4.0, 3.0, 2.0)),
        "true_intercept": (dro.true_intercept, 0.0),
        "noise_low": (dro.noise_low, -1.0),
        "noise_high": (dro.noise_high, 1.0),
        "wasserstein_radius": (dro.epsilon, 0.05),
        "cooperative_gradient_step_x": (dro.cooperative_alpha_x, 0.01),
        "gradient_step_lambda": (dro.alpha_lambda, 0.08),
        "cooperative_max_iterations": (dro.cooperative_max_iterations, 20_000),
        "downstream_gradient_step_x": (dro.wdro_alpha_x, 0.02),
        "downstream_max_iterations": (dro.wdro_max_iterations, 20_000),
        "minimum_iterations": (dro.min_iterations, 20),
        "objective_increment_tolerance": (
            dro.objective_increment_tolerance,
            1.0e-4,
        ),
        "lambda_margin": (dro.lambda_margin, 1.0),
        "gradient_clip_norm": (dro.gradient_clip_norm, 150.0),
        "init_x_low": (dro.init_x_low, 0.0),
        "init_x_high": (dro.init_x_high, 5.0),
        "init_lambda_low": (dro.init_lambda_low, 30.0),
        "init_lambda_high": (dro.init_lambda_high, 80.0),
    }
    for field, (observed, expected) in exact_dro_fields.items():
        _require_exact(observed, expected, field)

    exact_protocol_fields = {
        "support_size": (config.support_size, 30),
        "barycenter_step_size": (config.barycenter_eta, 0.9),
        "gossip_steps": (config.gossip_steps, 3),
        "barycenter_max_iterations": (config.barycenter_max_iterations, 120),
        "barycenter_objective_relative_delta_tolerance": (
            config.barycenter_objective_relative_tolerance,
            1.0e-5,
        ),
        "additional_edges": (
            tuple((left + 1, right + 1) for left, right in config.additional_edges),
            PAPER_SETTING_EDGES_ONE_BASED,
        ),
    }
    for field, (observed, expected) in exact_protocol_fields.items():
        _require_exact(observed, expected, field)

    graph = dict(raw["graph"])
    barycenter = dict(raw["decentralized_barycenter"])
    cooperative = dict(raw["cooperative_dro"])
    _require_exact(
        str(graph.get("topology")),
        "ieee_8910389_augmented_ring",
        "graph.topology",
    )
    _require_exact(
        str(barycenter.get("support_mass")),
        "uniform",
        "decentralized_barycenter.support_mass",
    )
    _require_exact(
        float(barycenter["support_consensus_diagnostic_tolerance"]),
        1.0e-5,
        "decentralized_barycenter.support_consensus_diagnostic_tolerance",
    )
    _require_exact(
        int(cooperative["track_every"]),
        1,
        "cooperative_dro.track_every",
    )
    if not isinstance(raw.get("compatibility_reference"), dict):
        raise ValueError(
            "paper-setting controlled-baseline runs require a frozen compatibility reference"
        )
    reference = dict(raw["compatibility_reference"])
    if set(reference) != {"snapshot_path", "snapshot_sha256"}:
        raise ValueError(
            "compatibility_reference must contain only snapshot_path and snapshot_sha256"
        )


def _resolve_project_path(path: Path) -> Path:
    resolved = path if path.is_absolute() else PROJECT_ROOT / path
    return resolved.resolve()


def _resolve_output_dir(raw: dict[str, Any], override: str | None) -> Path:
    value = raw.get("output_dir") if override is None else override
    if value is None:
        raise ValueError("output_dir is required")
    output_dir = _resolve_project_path(Path(str(value)))
    if output_dir == PROJECT_ROOT or PROJECT_ROOT not in output_dir.parents:
        raise ValueError("output_dir must be a project-local subdirectory")
    return output_dir


def _safe_figure_basename(raw: Any) -> str:
    value = str(raw)
    candidate = Path(value)
    if (
        not value
        or value in {".", ".."}
        or candidate.is_absolute()
        or candidate.name != value
        or "/" in value
        or "\\" in value
    ):
        raise ValueError("figure_basename must be a safe single file stem")
    return value


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(
        path,
        json.dumps(json_ready(payload), indent=2, sort_keys=True, allow_nan=False)
        + "\n",
    )


def _write_yaml(path: Path, payload: Any) -> None:
    _atomic_write_text(
        path,
        yaml.safe_dump(json_ready(payload), sort_keys=False),
    )


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    _atomic_write_text(path, buffer.getvalue())


def _write_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        save_npz: Any = np.savez_compressed
        save_npz(handle, **arrays)
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _project_relative(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT).as_posix()


def _artifact_record(path: Path) -> dict[str, Any]:
    return {
        "path": _project_relative(path),
        "sha256": _sha256(path),
        "size_bytes": int(path.stat().st_size),
    }


def _load_compatibility_reference(
    raw: dict[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    pointer = raw.get("compatibility_reference")
    if not isinstance(pointer, dict):
        return None, None
    if set(pointer) != {"snapshot_path", "snapshot_sha256"}:
        raise ValueError(
            "compatibility_reference must contain only snapshot_path and snapshot_sha256"
        )
    snapshot_path = _resolve_project_path(Path(str(pointer["snapshot_path"])))
    if snapshot_path == PROJECT_ROOT or PROJECT_ROOT not in snapshot_path.parents:
        raise ValueError("compatibility snapshot must be project-local")
    if not snapshot_path.is_file():
        raise FileNotFoundError(f"compatibility snapshot not found: {snapshot_path}")
    expected_hash = str(pointer["snapshot_sha256"]).lower()
    observed_hash = _sha256(snapshot_path)
    if observed_hash != expected_hash:
        raise ValueError(
            "compatibility snapshot SHA256 mismatch: "
            f"expected {expected_hash}, observed {observed_hash}"
        )
    with snapshot_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("compatibility snapshot must be a JSON mapping")
    if int(payload.get("schema_version", -1)) != 1:
        raise ValueError("unsupported compatibility snapshot schema")
    if payload.get("reference_kind") != "clean_room_adapter_stability_snapshot":
        raise ValueError("unexpected compatibility snapshot kind")
    if payload.get("paper_exact_claim_allowed") is not False:
        raise ValueError("compatibility snapshot must prohibit paper-exact claims")
    if payload.get("original_upstream_per_seed_artifact", object()) is not None:
        raise ValueError(
            "compatibility snapshot must record the missing upstream per-seed artifact"
        )
    bindings = payload.get("generator_source_bindings")
    if not isinstance(bindings, list) or not bindings:
        raise ValueError(
            "compatibility snapshot must bind its clean-room generator sources"
        )
    verified_bindings = []
    for binding in bindings:
        if not isinstance(binding, dict) or set(binding) != {"path", "sha256"}:
            raise ValueError(
                "generator source bindings must contain only path and sha256"
            )
        source_path = _resolve_project_path(Path(str(binding["path"])))
        if source_path == PROJECT_ROOT or PROJECT_ROOT not in source_path.parents:
            raise ValueError("generator source binding must be project-local")
        if not source_path.is_file():
            raise FileNotFoundError(
                f"generator source binding not found: {source_path}"
            )
        expected_source_hash = str(binding["sha256"]).lower()
        observed_source_hash = _sha256(source_path)
        if observed_source_hash != expected_source_hash:
            raise ValueError(
                "generator source binding SHA256 mismatch for "
                f"{_project_relative(source_path)}: expected "
                f"{expected_source_hash}, observed {observed_source_hash}"
            )
        verified_bindings.append(_artifact_record(source_path))
    payload["_verified_generator_source_bindings"] = verified_bindings
    return payload, _artifact_record(snapshot_path)


def _run_seed_with_frozen_gossip(
    config: NodewiseProtocolConfig, seed: int
) -> NodewiseProtocolResult:
    """Run one seed with the gossip implementation bound by the 10-seed authority."""

    expected_hash = "b92972d41f0cd78ea9704c4295e1d5bec4793cb491c056a01316ece74eff6942"
    if _sha256(FROZEN_WBDRO_GOSSIP_PATH) != expected_hash:
        raise ValueError("frozen WDRO gossip source hash mismatch")
    spec = importlib.util.spec_from_file_location(
        "decentralized_wb._wbdro_frozen_gossip", FROZEN_WBDRO_GOSSIP_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("unable to load frozen WDRO gossip source")
    frozen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frozen)
    import decentralized_wb.least_squares_wbdro as protocol_module

    protocol_module.gossip_message_passing = frozen.gossip_message_passing
    return run_seed_nodewise_protocol(config, seed)


def _run_protocols(
    config: NodewiseProtocolConfig,
    seeds: list[int],
    max_parallel: int,
) -> list[NodewiseProtocolResult]:
    workers = min(max(1, int(max_parallel)), len(seeds))
    if workers == 1:
        return [_run_seed_with_frozen_gossip(config, seed) for seed in seeds]
    results: list[NodewiseProtocolResult] = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_run_seed_with_frozen_gossip, config, seed): seed
            for seed in seeds
        }
        for future in as_completed(futures):
            results.append(future.result())
    return sorted(results, key=lambda result: result.seed)


def _state_artifacts(
    results: list[NodewiseProtocolResult],
    config: NodewiseProtocolConfig,
    output_dir: Path,
) -> dict[int, dict[str, Any]]:
    records: dict[int, dict[str, Any]] = {}
    for result in results:
        data = generate_seed_data(config.dro, result.seed)
        path = output_dir / "node_states" / f"seed_{result.seed}.npz"
        _write_npz(
            path,
            cooperative_decisions=result.cooperative.x_values,
            cooperative_lambdas=result.cooperative.lambda_values,
            cooperative_mean_decision_compatibility=(
                result.cooperative.mean_decision
            ),
            dec_wbdro_local_supports=result.barycenter.local_supports,
            dec_wbdro_mean_support_compatibility=result.barycenter.mean_support,
            dec_wbdro_node_decisions=np.stack(
                [solve.decision for solve in result.node_support_wdro]
            ),
            dec_wbdro_node_lambdas=np.asarray(
                [solve.lambda_value for solve in result.node_support_wdro]
            ),
            dec_wbdro_mean_support_decision_compatibility=(
                result.mean_support_wdro.decision
            ),
            cooperative_node_validation_losses=result.cooperative.node_losses,
            dec_wbdro_node_validation_losses=result.node_losses,
            validation_features=data.validation_features,
            validation_targets=data.validation_targets,
        )
        records[result.seed] = _artifact_record(path)
    return records


def _raw_node_rows(
    results: list[NodewiseProtocolResult],
    state_records: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for result in results:
        shared = {
            "seed": result.seed,
            "node_count": len(result.node_losses),
            "post_hoc_average_used": False,
            "state_artifact": state_records[result.seed]["path"],
            "state_artifact_sha256": state_records[result.seed]["sha256"],
        }
        for index, loss in enumerate(result.cooperative.node_losses, start=1):
            rows.append(
                {
                    **shared,
                    "method": COOPERATIVE_METHOD,
                    "agent": index,
                    "validation_loss": float(loss),
                    "loss_dispersion_rms": result.cooperative.node_loss_dispersion_rms,
                    "loss_range": result.cooperative.node_loss_max_minus_min,
                    "state_consensus_error": result.cooperative.consensus_error,
                    "solver_status": result.cooperative.status,
                    "optimization_iterations": result.cooperative.iterations,
                    "barycenter_iterations": "",
                    "communication_rounds": result.cooperative.iterations,
                }
            )
        for index, (loss, solve) in enumerate(
            zip(result.node_losses, result.node_support_wdro, strict=True),
            start=1,
        ):
            rows.append(
                {
                    **shared,
                    "method": DEC_WBDRO_METHOD,
                    "agent": index,
                    "validation_loss": float(loss),
                    "loss_dispersion_rms": result.node_loss_dispersion_rms,
                    "loss_range": result.node_loss_max_minus_min,
                    "state_consensus_error": result.barycenter.support_consensus_rmse,
                    "solver_status": solve.status,
                    "optimization_iterations": solve.iterations,
                    "barycenter_iterations": result.barycenter.iterations,
                    "communication_rounds": result.barycenter.communication_rounds,
                }
            )
    return sorted(
        rows,
        key=lambda row: (
            int(row["seed"]),
            METHOD_ORDER.index(str(row["method"])),
            int(row["agent"]),
        ),
    )


def _seed_summary_rows(
    results: list[NodewiseProtocolResult],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for result in results:
        rows.extend(
            [
                {
                    "seed": result.seed,
                    "method": COOPERATIVE_METHOD,
                    "node_loss_mean": float(result.cooperative.node_losses.mean()),
                    "loss_dispersion_rms": result.cooperative.node_loss_dispersion_rms,
                    "loss_range": result.cooperative.node_loss_max_minus_min,
                    "state_consensus_error": result.cooperative.consensus_error,
                    "compatibility_readout_loss": result.cooperative.mean_state_loss,
                    "node_count": len(result.cooperative.node_losses),
                    "all_node_solves_ok": result.cooperative.status == "ok",
                    "barycenter_objective_status": "",
                    "support_consensus_diagnostic_tolerance": "",
                    "support_consensus_diagnostic_tolerance_met": "",
                    "post_hoc_average_used_for_node_losses": False,
                },
                {
                    "seed": result.seed,
                    "method": DEC_WBDRO_METHOD,
                    "node_loss_mean": float(result.node_losses.mean()),
                    "loss_dispersion_rms": result.node_loss_dispersion_rms,
                    "loss_range": result.node_loss_max_minus_min,
                    "state_consensus_error": result.barycenter.support_consensus_rmse,
                    "compatibility_readout_loss": (
                        result.mean_support_wdro.validation_loss
                    ),
                    "node_count": len(result.node_losses),
                    "all_node_solves_ok": all(
                        solve.status == "ok" for solve in result.node_support_wdro
                    ),
                    "barycenter_objective_status": result.barycenter.status,
                    "support_consensus_diagnostic_tolerance": (
                        result.barycenter.support_consensus_diagnostic_tolerance
                    ),
                    "support_consensus_diagnostic_tolerance_met": (
                        result.barycenter.support_consensus_diagnostic_tolerance_met
                    ),
                    "post_hoc_average_used_for_node_losses": False,
                },
            ]
        )
    return rows


def _node_summary_rows(
    raw_rows: list[dict[str, Any]],
    seeds: list[int],
    node_count: int,
) -> list[dict[str, Any]]:
    rows = []
    for method in METHOD_ORDER:
        for agent in range(1, node_count + 1):
            values = np.asarray(
                [
                    float(row["validation_loss"])
                    for row in raw_rows
                    if row["method"] == method and int(row["agent"]) == agent
                ],
                dtype=float,
            )
            if values.size != len(seeds):
                raise ValueError("raw node rows are not seed-agent complete")
            rows.append(
                {
                    "method": method,
                    "agent": agent,
                    "seed_count": int(values.size),
                    "mean_validation_loss": float(values.mean()),
                    "sample_std_validation_loss": (
                        float(values.std(ddof=1)) if values.size > 1 else 0.0
                    ),
                    "min_validation_loss": float(values.min()),
                    "max_validation_loss": float(values.max()),
                }
            )
    return rows


def _method_summary(
    raw_rows: list[dict[str, Any]],
    seed_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for method in METHOD_ORDER:
        values = np.asarray(
            [
                float(row["validation_loss"])
                for row in raw_rows
                if row["method"] == method
            ],
            dtype=float,
        )
        dispersions = np.asarray(
            [
                float(row["loss_dispersion_rms"])
                for row in seed_rows
                if row["method"] == method
            ],
            dtype=float,
        )
        summary[method] = {
            "node_observation_count": int(values.size),
            "mean_validation_loss": float(values.mean()),
            "sample_std_validation_loss": (
                float(values.std(ddof=1)) if values.size > 1 else 0.0
            ),
            "min_validation_loss": float(values.min()),
            "max_validation_loss": float(values.max()),
            "mean_seed_loss_dispersion_rms": float(dispersions.mean()),
            "sample_std_seed_loss_dispersion_rms": (
                float(dispersions.std(ddof=1)) if dispersions.size > 1 else 0.0
            ),
            "min_seed_loss_dispersion_rms": float(dispersions.min()),
            "max_seed_loss_dispersion_rms": float(dispersions.max()),
        }
    cooperative = summary[COOPERATIVE_METHOD]
    decentralized = summary[DEC_WBDRO_METHOD]
    summary["comparison"] = {
        "dec_minus_cooperative_node_loss": (
            decentralized["mean_validation_loss"]
            - cooperative["mean_validation_loss"]
        ),
        "dec_relative_change_percent": 100.0
        * (
            decentralized["mean_validation_loss"]
            - cooperative["mean_validation_loss"]
        )
        / cooperative["mean_validation_loss"],
        "dec_to_cooperative_mean_dispersion_ratio": (
            decentralized["mean_seed_loss_dispersion_rms"]
            / cooperative["mean_seed_loss_dispersion_rms"]
        ),
    }
    return summary


def _paired_seed_inference(
    seed_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare methods with seed, rather than node, as the sampling unit."""

    seeds = sorted({int(row["seed"]) for row in seed_rows})
    values: dict[str, np.ndarray] = {}
    for method in METHOD_ORDER:
        method_values = []
        for seed in seeds:
            matches = [
                float(row["node_loss_mean"])
                for row in seed_rows
                if int(row["seed"]) == seed and row["method"] == method
            ]
            if len(matches) != 1:
                raise ValueError(
                    "paired inference requires one method summary per seed"
                )
            method_values.append(matches[0])
        values[method] = np.asarray(method_values, dtype=float)

    cooperative = values[COOPERATIVE_METHOD]
    decentralized = values[DEC_WBDRO_METHOD]
    differences = decentralized - cooperative
    paired_t = ttest_rel(decentralized, cooperative, alternative="two-sided")
    signed_rank = wilcoxon(
        decentralized,
        cooperative,
        alternative="two-sided",
        method="auto",
    )
    return {
        "sampling_unit": "seed",
        "pairing": "same_seed_same_generated_dataset",
        "metric": "mean_node_local_validation_loss_per_seed",
        "contrast": "dec_wbdro_minus_cooperative_dro",
        "alternative": "two_sided",
        "primary_test": "paired_t_test",
        "seed_count": len(seeds),
        "seeds": seeds,
        "mean_paired_difference": float(differences.mean()),
        "sample_std_paired_difference": (
            float(differences.std(ddof=1)) if len(differences) > 1 else 0.0
        ),
        "paired_t_test": {
            "statistic": float(paired_t.statistic),
            "degrees_of_freedom": int(paired_t.df),
            "p_value": float(paired_t.pvalue),
        },
        "wilcoxon_signed_rank_sensitivity": {
            "statistic": float(signed_rank.statistic),
            "p_value": float(signed_rank.pvalue),
            "scipy_method": "auto",
        },
        "interpretation_guard": (
            "Seed count was extended prospectively from 10 to 30 without "
            "seed selection; significance is reported, not targeted."
        ),
    }


def _terminal_decision_alignment_checks(
    results: list[NodewiseProtocolResult],
    config: NodewiseProtocolConfig,
    raw_rows: list[dict[str, Any]],
    *,
    tolerance: float = 1.0e-12,
) -> dict[str, dict[str, Any]]:
    """Recompute every plotted loss from its same-seed terminal node decision."""

    observed_rows: dict[tuple[int, str, int], float] = {}
    duplicate_keys: list[tuple[int, str, int]] = []
    for row in raw_rows:
        key = (int(row["seed"]), str(row["method"]), int(row["agent"]))
        if key in observed_rows:
            duplicate_keys.append(key)
        observed_rows[key] = float(row["validation_loss"])

    expected_keys: set[tuple[int, str, int]] = set()
    cooperative_deltas: list[float] = []
    decentralized_deltas: list[float] = []
    for result in results:
        data = generate_seed_data(config.dro, result.seed)
        for index, decision in enumerate(result.cooperative.x_values, start=1):
            key = (result.seed, COOPERATIVE_METHOD, index)
            expected_keys.add(key)
            recomputed = validation_loss(
                decision,
                data.validation_features,
                data.validation_targets,
            )
            cooperative_deltas.append(abs(observed_rows[key] - recomputed))
        for index, solve in enumerate(result.node_support_wdro, start=1):
            key = (result.seed, DEC_WBDRO_METHOD, index)
            expected_keys.add(key)
            recomputed = validation_loss(
                solve.decision,
                data.validation_features,
                data.validation_targets,
            )
            decentralized_deltas.append(abs(observed_rows[key] - recomputed))

    observed_keys = set(observed_rows)
    key_alignment_passed = (
        not duplicate_keys and observed_keys == expected_keys
    )

    def _delta_check(values: list[float]) -> dict[str, Any]:
        maximum = max(values, default=float("inf"))
        return {
            "maximum_absolute_delta": maximum,
            "absolute_tolerance": tolerance,
            "passed": bool(maximum <= tolerance),
        }

    return {
        "node_row_keys_match_terminal_states": {
            "duplicate_keys": [list(key) for key in duplicate_keys],
            "missing_keys": [
                list(key) for key in sorted(expected_keys - observed_keys)
            ],
            "unexpected_keys": [
                list(key) for key in sorted(observed_keys - expected_keys)
            ],
            "passed": key_alignment_passed,
        },
        "cooperative_losses_recomputed_from_terminal_node_decisions": (
            _delta_check(cooperative_deltas)
        ),
        "dec_wbdro_losses_recomputed_from_terminal_node_decisions": (
            _delta_check(decentralized_deltas)
        ),
    }


def _compatibility_report(
    raw: dict[str, Any],
    config: NodewiseProtocolConfig,
    results: list[NodewiseProtocolResult],
    raw_rows: list[dict[str, Any]],
    method_summary: dict[str, Any],
) -> dict[str, Any]:
    reference, reference_artifact = _load_compatibility_reference(raw)
    expected_rows = (
        2
        * len(results)
        * int(results[0].cooperative.node_losses.size)
        if results
        else 0
    )
    protocol_checks = {
        "node_row_count": {
            "observed": len(raw_rows),
            "expected": expected_rows,
            "passed": len(raw_rows) == expected_rows,
        },
        "all_losses_finite_nonnegative": {
            "passed": all(
                np.isfinite(float(row["validation_loss"]))
                and float(row["validation_loss"]) >= 0.0
                for row in raw_rows
            )
        },
        "all_node_solves_ok": {
            "passed": all(row["solver_status"] == "ok" for row in raw_rows)
        },
        "all_barycenter_runs_objective_converged": {
            "passed": all(
                result.barycenter.status == "objective_converged"
                for result in results
            )
        },
        "support_consensus_diagnostic_is_nonbinding": {
            "tolerance": config.support_consensus_diagnostic_tolerance,
            "threshold_met_by_seed": {
                str(result.seed): (
                    result.barycenter.support_consensus_diagnostic_tolerance_met
                )
                for result in results
            },
            "participates_in_stopping": False,
            "participates_in_promotion_gate": False,
            "passed": all(
                result.barycenter.support_consensus_diagnostic_tolerance
                == config.support_consensus_diagnostic_tolerance
                for result in results
            ),
        },
        "post_hoc_average_used_for_plotted_node_losses": {
            "observed": False,
            "expected": False,
            "passed": all(
                row["post_hoc_average_used"] is False for row in raw_rows
            ),
        },
        **_terminal_decision_alignment_checks(results, config, raw_rows),
    }
    if reference is None:
        if (
            raw.get("claim_tier") != "proxy-diagnostic"
            or raw.get("evaluation_scope") != "smoke_only"
        ):
            raise ValueError(
                "only explicit proxy-diagnostic smoke runs may omit "
                "compatibility_reference"
            )
        passed = all(bool(check["passed"]) for check in protocol_checks.values())
        return {
            "status": "not_applicable_smoke",
            "absolute_tolerance": None,
            "per_seed_checks": [],
            "aggregate_checks": [],
            "protocol_checks": protocol_checks,
            "reference_artifact": None,
            "passed": passed,
        }

    tolerance = float(reference["absolute_tolerance"])
    expected_by_method = {
        COOPERATIVE_METHOD: {
            int(seed): float(value)
            for seed, value in reference[
                "cooperative_mean_state_validation_loss"
            ].items()
        },
        DEC_WBDRO_METHOD: {
            int(seed): float(value)
            for seed, value in reference[
                "dec_wbdro_mean_support_validation_loss"
            ].items()
        },
    }
    reference_seeds = tuple(int(seed) for seed in reference["seeds"])
    run_seeds = tuple(result.seed for result in results)
    reference_is_verified_subset = (
        set(reference_seeds).issubset(run_seeds)
        and all(
            set(expected_by_method[method]) == set(reference_seeds)
            for method in METHOD_ORDER
        )
    )
    protocol_checks["reference_seed_list_is_verified_run_subset"] = {
        "reference_seeds": list(reference_seeds),
        "run_seeds": list(run_seeds),
        "passed": reference_is_verified_subset,
    }

    aggregate_reference = dict(reference["aggregate_reference"])
    aggregate_internal_deltas: list[float] = []
    for method in METHOD_ORDER:
        values = np.asarray(
            [
                expected_by_method[method][seed]
                for seed in sorted(expected_by_method[method])
            ],
            dtype=float,
        )
        stored = dict(aggregate_reference[method])
        aggregate_internal_deltas.extend(
            [
                abs(float(stored["mean"]) - float(values.mean())),
                abs(
                    float(stored["sample_std"])
                    - float(values.std(ddof=1))
                ),
            ]
        )
    maximum_internal_delta = max(aggregate_internal_deltas)
    protocol_checks["reference_aggregate_matches_per_seed_values"] = {
        "maximum_absolute_delta": maximum_internal_delta,
        "absolute_tolerance": tolerance,
        "passed": maximum_internal_delta <= tolerance,
    }
    observed_by_method = {
        COOPERATIVE_METHOD: {
            result.seed: result.cooperative.mean_state_loss
            for result in results
            if result.seed in reference_seeds
        },
        DEC_WBDRO_METHOD: {
            result.seed: result.mean_support_wdro.validation_loss
            for result in results
            if result.seed in reference_seeds
        },
    }
    per_seed = []
    aggregate = []
    for method in METHOD_ORDER:
        if set(expected_by_method[method]) != set(observed_by_method[method]):
            raise ValueError(f"compatibility seed set mismatch for {method}")
        for seed in sorted(expected_by_method[method]):
            expected = expected_by_method[method][seed]
            observed = observed_by_method[method][seed]
            delta = observed - expected
            per_seed.append(
                {
                    "method": method,
                    "seed": seed,
                    "expected_validation_loss": expected,
                    "observed_validation_loss": observed,
                    "delta": delta,
                    "absolute_delta": abs(delta),
                    "passed": abs(delta) <= tolerance,
                }
            )
        expected_values = np.asarray(
            [expected_by_method[method][seed] for seed in sorted(expected_by_method[method])]
        )
        observed_values = np.asarray(
            [observed_by_method[method][seed] for seed in sorted(observed_by_method[method])]
        )
        for statistic, expected, observed in (
            ("mean", expected_values.mean(), observed_values.mean()),
            (
                "sample_std",
                expected_values.std(ddof=1),
                observed_values.std(ddof=1),
            ),
        ):
            delta = float(observed - expected)
            aggregate.append(
                {
                    "method": method,
                    "statistic": statistic,
                    "expected": float(expected),
                    "observed": float(observed),
                    "delta": delta,
                    "absolute_delta": abs(delta),
                    "passed": abs(delta) <= tolerance,
                }
            )
    passed = (
        all(bool(check["passed"]) for check in protocol_checks.values())
        and all(bool(check["passed"]) for check in per_seed)
        and all(bool(check["passed"]) for check in aggregate)
    )
    return {
        "status": "passed" if passed else "failed",
        "source": reference.get("reference_kind"),
        "evidence_scope": reference.get("evidence_scope"),
        "generator_scope": reference.get("generator_scope"),
        "generator_source_bindings": reference.get(
            "_verified_generator_source_bindings"
        ),
        "original_upstream_per_seed_artifact": reference.get(
            "original_upstream_per_seed_artifact"
        ),
        "paper_exact_claim_allowed": reference.get(
            "paper_exact_claim_allowed"
        ),
        "provenance_limitations": reference.get("provenance_limitations", []),
        "reference_artifact": reference_artifact,
        "absolute_tolerance": tolerance,
        "maximum_absolute_per_seed_delta": max(
            check["absolute_delta"] for check in per_seed
        ),
        "per_seed_checks": per_seed,
        "aggregate_checks": aggregate,
        "protocol_checks": protocol_checks,
        "nodewise_method_summary": method_summary,
        "passed": passed,
    }


def _read_raw_node_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _plot(
    raw_csv: Path,
    output_png: Path,
    output_pdf: Path,
) -> None:
    rows = _read_raw_node_csv(raw_csv)
    seeds = sorted({int(row["seed"]) for row in rows})
    agents = sorted({int(row["agent"]) for row in rows})
    by_method = {}
    dispersions = {}
    for method in METHOD_ORDER:
        matrix = np.asarray(
            [
                [
                    float(
                        next(
                            row["validation_loss"]
                            for row in rows
                            if row["method"] == method
                            and int(row["seed"]) == seed
                            and int(row["agent"]) == agent
                        )
                    )
                    for agent in agents
                ]
                for seed in seeds
            ]
        )
        by_method[method] = matrix
        dispersions[method] = np.sqrt(
            np.mean(
                (matrix - matrix.mean(axis=1, keepdims=True)) ** 2,
                axis=1,
            )
        )

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
            "axes.labelsize": 11.5,
            "axes.titlesize": 12.0,
            "xtick.labelsize": 9.3,
            "ytick.labelsize": 9.3,
            "legend.fontsize": 10.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, (loss_ax, dispersion_ax) = plt.subplots(
        1,
        2,
        figsize=(7.25, 3.0),
        dpi=220,
        gridspec_kw={"width_ratios": [1.18, 1.0]},
    )
    handles = []
    for method in METHOD_ORDER:
        values = by_method[method]
        mean = values.mean(axis=0)
        sample_std = (
            values.std(axis=0, ddof=1)
            if values.shape[0] > 1
            else np.zeros(values.shape[1])
        )
        style = METHOD_STYLES[method]
        loss_ax.fill_between(
            agents,
            mean - sample_std,
            mean + sample_std,
            color=style["color"],
            alpha=0.15,
            linewidth=0.0,
        )
        (handle,) = loss_ax.plot(
            agents,
            mean,
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            linewidth=2.0,
            markersize=4.3,
            markerfacecolor="white",
            markeredgewidth=1.2,
            label=METHOD_LABELS[method],
        )
        handles.append(handle)
    loss_ax.set_title("(a) Node-local validation loss", fontweight="bold")
    loss_ax.set_xlabel("Agent")
    loss_ax.set_ylabel("Validation loss")
    loss_ax.set_xticks(agents)

    x_values = np.arange(len(seeds), dtype=float)
    for method in METHOD_ORDER:
        style = METHOD_STYLES[method]
        dispersion_ax.plot(
            x_values,
            dispersions[method],
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            linewidth=1.8,
            markersize=4.2,
            markerfacecolor="white",
            markeredgewidth=1.1,
        )
    maximum = max(float(values.max()) for values in dispersions.values())
    dispersion_ax.set_ylim(0.0, max(0.001, 1.12 * maximum))
    dispersion_ax.set_title("(b) Within-network loss dispersion", fontweight="bold")
    dispersion_ax.set_xlabel("Seed")
    dispersion_ax.set_ylabel("RMS loss disagreement")
    tick_count = min(10, len(seeds))
    tick_indices = np.unique(
        np.linspace(0, len(seeds) - 1, tick_count, dtype=int)
    )
    dispersion_ax.set_xticks(x_values[tick_indices])
    dispersion_ax.set_xticklabels(
        [str(seeds[index]) for index in tick_indices],
        rotation=45,
        ha="right",
    )

    for axis in (loss_ax, dispersion_ax):
        axis.grid(True, color="#D8D8D8", linewidth=0.65, alpha=0.8)
        axis.set_axisbelow(True)
        for spine in axis.spines.values():
            spine.set_color("#555555")
            spine.set_linewidth(0.8)
        axis.tick_params(width=0.8, length=3.0)
    fig.legend(
        handles,
        [METHOD_LABELS[method] for method in METHOD_ORDER],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        frameon=False,
        ncol=2,
        handlelength=2.4,
        columnspacing=1.6,
    )
    fig.subplots_adjust(
        left=0.093,
        right=0.987,
        bottom=0.235,
        top=0.76,
        wspace=0.34,
    )
    metadata = {
        "Title": "Node-local least-squares DRO validation and loss dispersion",
        "Subject": f"Derived from {_project_relative(raw_csv)}",
        "Creator": "decentralized-wasserstein-barycenter clean-room runner",
    }
    fig.savefig(output_png, dpi=220, metadata={"Software": metadata["Creator"]})
    fig.savefig(output_pdf, metadata=metadata)
    plt.close(fig)


def _git_commit() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _git_tracked_dirty() -> bool | None:
    result = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return bool(result.stdout.strip()) if result.returncode == 0 else None


def _dependency_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for package in ("numpy", "scipy", "POT", "matplotlib", "PyYAML"):
        try:
            versions[package] = importlib_metadata.version(package)
        except importlib_metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _execution_environment() -> dict[str, Any]:
    numpy_build = np.show_config(mode="dicts")
    build_dependencies = (
        numpy_build.get("Build Dependencies", {})
        if isinstance(numpy_build, dict)
        else {}
    )
    blas = (
        build_dependencies.get("blas", {})
        if isinstance(build_dependencies, dict)
        else {}
    )
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "parallel_backend": "concurrent.futures.ProcessPoolExecutor",
        "thread_environment": {
            key: os.environ.get(key) for key in THREAD_ENVIRONMENT_KEYS
        },
        "numpy_blas": {
            "name": blas.get("name"),
            "version": blas.get("version"),
            "openblas_configuration": blas.get("openblas configuration"),
        }
        if isinstance(blas, dict)
        else {},
    }


def _source_records() -> list[dict[str, Any]]:
    candidates = [
        PROJECT_SRC / "decentralized_wb" / "least_squares_dro.py",
        PROJECT_SRC / "decentralized_wb" / "least_squares_wbdro.py",
        Path(__file__),
        PROJECT_SRC / "decentralized_wb" / "distributions.py",
        PROJECT_SRC / "decentralized_wb" / "continuous.py",
        PROJECT_SRC / "decentralized_wb" / "interpolate.py",
        FROZEN_WBDRO_GOSSIP_PATH,
        PROJECT_SRC / "decentralized_wb" / "ot_solver.py",
    ]
    return [_artifact_record(path) for path in candidates]


def run(
    *,
    config_path: Path,
    output_dir_override: str | None,
    max_parallel: int,
    precomputed_results: list[NodewiseProtocolResult] | None = None,
) -> dict[str, Any]:
    raw = _load_yaml(config_path)
    config = _protocol_config(raw)
    seeds = [int(value) for value in raw["seeds"]]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("seeds must be non-empty and unique")
    if int(max_parallel) < 1:
        raise ValueError("max_parallel must be positive")
    basename = _safe_figure_basename(
        raw.get("figure_basename", "wbdro_nodewise_consensus")
    )
    _validate_claim_contract(raw, config, seeds)
    output_dir = _resolve_output_dir(raw, output_dir_override)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            "output_dir must be absent or empty so stale formal artifacts cannot survive"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_config_path = output_dir / "resolved_config.yaml"
    effective_config = copy.deepcopy(raw)
    effective_config["output_dir"] = _project_relative(output_dir)
    execution_environment = _execution_environment()
    effective_config["execution"] = {
        "max_parallel": int(max_parallel),
        **execution_environment,
    }
    _write_yaml(resolved_config_path, effective_config)

    if precomputed_results is None:
        results = _run_protocols(config, seeds, max_parallel)
    else:
        results = sorted(precomputed_results, key=lambda result: result.seed)
        if [result.seed for result in results] != seeds:
            raise ValueError(
                "precomputed results must match the configured seed order exactly"
            )
    state_records = _state_artifacts(results, config, output_dir)
    raw_rows = _raw_node_rows(results, state_records)
    raw_csv_path = output_dir / "raw_node_metrics.csv"
    raw_fields = [
        "seed",
        "method",
        "agent",
        "validation_loss",
        "loss_dispersion_rms",
        "loss_range",
        "state_consensus_error",
        "solver_status",
        "optimization_iterations",
        "barycenter_iterations",
        "communication_rounds",
        "node_count",
        "post_hoc_average_used",
        "state_artifact",
        "state_artifact_sha256",
    ]
    _write_csv(raw_csv_path, raw_rows, raw_fields)
    seed_rows = _seed_summary_rows(results)
    seed_summary_path = output_dir / "seed_summary.csv"
    _write_csv(
        seed_summary_path,
        seed_rows,
        [
            "seed",
            "method",
            "node_loss_mean",
            "loss_dispersion_rms",
            "loss_range",
            "state_consensus_error",
            "compatibility_readout_loss",
            "node_count",
            "all_node_solves_ok",
            "barycenter_objective_status",
            "support_consensus_diagnostic_tolerance",
            "support_consensus_diagnostic_tolerance_met",
            "post_hoc_average_used_for_node_losses",
        ],
    )
    node_rows = _node_summary_rows(
        raw_rows,
        seeds,
        config.dro.agent_count,
    )
    node_summary_path = output_dir / "node_summary.csv"
    _write_csv(
        node_summary_path,
        node_rows,
        [
            "method",
            "agent",
            "seed_count",
            "mean_validation_loss",
            "sample_std_validation_loss",
            "min_validation_loss",
            "max_validation_loss",
        ],
    )
    method_summary = _method_summary(raw_rows, seed_rows)
    paired_inference = _paired_seed_inference(seed_rows)
    compatibility = _compatibility_report(
        raw,
        config,
        results,
        raw_rows,
        method_summary,
    )
    compatibility_path = output_dir / "compatibility_report.json"
    _write_json(compatibility_path, compatibility)
    reproduction_gate = {
        "paper_exact_promotion_status": "not_eligible",
        "blocking_inputs": [
            (
                "The original experiment does not report terminal node states "
                "or node-local validation losses, so no paper scalar "
                "exists for a direct nodewise reproduction delta."
            ),
            *compatibility.get("provenance_limitations", []),
        ],
        "proxy_inputs": [],
        "metric_name": "node_local_validation_loss",
        "paper_value": None,
        "reproduction_value": {
            method: method_summary[method]["mean_validation_loss"]
            for method in METHOD_ORDER
        },
        "delta": None,
        "status": (
            (
                "controlled_baseline_validated"
                if raw.get("claim_tier") == "controlled-baseline"
                else "proxy_diagnostic_validated"
            )
            if compatibility["passed"]
            else "compatibility_gate_failed"
        ),
        "evidence_path": _project_relative(raw_csv_path),
        "compatibility_evidence_path": _project_relative(compatibility_path),
    }
    metrics_path = output_dir / "metrics.json"
    _write_json(
        metrics_path,
        {
            "schema_version": 1,
            "experiment": raw["experiment"],
            "claim_tier": raw.get("claim_tier"),
            "protocol_fidelity": raw.get("protocol_fidelity"),
            "evaluation_scope": raw.get("evaluation_scope"),
            "seed_count": len(seeds),
            "seeds": seeds,
            "agent_count": config.dro.agent_count,
            "node_metric_count": len(raw_rows),
            "metric_name": "node_local_validation_loss",
            "metric_direction": "lower_is_better",
            "loss_dispersion_definition": (
                "sqrt(mean_i((node_loss_i - mean_node_loss)^2))"
            ),
            "loss_dispersion_interpretation": (
                "loss-space deployment diagnostic; not a strict consensus "
                "residual in decision or support space"
            ),
            "support_consensus_diagnostic": {
                "definition": (
                    "sqrt(mean((local_support - mean_support)^2)) in the "
                    "original regression-sample coordinates"
                ),
                "tolerance": config.support_consensus_diagnostic_tolerance,
                "threshold_met_by_seed": {
                    str(result.seed): (
                        result.barycenter.support_consensus_diagnostic_tolerance_met
                    )
                    for result in results
                },
                "participates_in_stopping": False,
                "participates_in_promotion_gate": False,
                "interpretation": (
                    "nonbinding support-space reference; barycenter stopping "
                    "uses objective relative delta only"
                ),
            },
            "post_hoc_average_used_for_node_losses": False,
            "reproduction_gate": reproduction_gate,
            "method_summary": method_summary,
            "paired_seed_inference": paired_inference,
            "node_summary": node_rows,
            "seed_summary": seed_rows,
            "compatibility": compatibility,
            "state_artifacts": state_records,
        },
    )
    if not compatibility["passed"]:
        raise RuntimeError(
            f"compatibility gate failed; see {_project_relative(compatibility_path)}"
        )

    figure_png = output_dir / f"{basename}.png"
    figure_pdf = output_dir / f"{basename}.pdf"
    _plot(raw_csv_path, figure_png, figure_pdf)
    artifacts = [
        resolved_config_path,
        raw_csv_path,
        seed_summary_path,
        node_summary_path,
        compatibility_path,
        metrics_path,
        figure_png,
        figure_pdf,
        *[
            output_dir / record["path"].split(f"{_project_relative(output_dir)}/", 1)[-1]
            for record in state_records.values()
        ],
    ]
    manifest_path = output_dir / "manifest.json"
    _write_json(
        manifest_path,
        {
            "schema_version": 1,
            "experiment": raw["experiment"],
            "status": "complete",
            "claim_tier": raw.get("claim_tier"),
            "protocol_fidelity": raw.get("protocol_fidelity"),
            "git_commit": _git_commit(),
            "git_tracked_dirty": _git_tracked_dirty(),
            "max_parallel": int(max_parallel),
            "execution_environment": execution_environment,
            "dependency_versions": _dependency_versions(),
            "effective_invocation": [
                "python",
                "scripts/run_wbdro_nodewise_consensus.py",
                "--config",
                _project_relative(config_path),
                "--output-dir",
                _project_relative(output_dir),
                "--max-parallel",
                str(int(max_parallel)),
            ],
            "paper_exact_promotion_status": reproduction_gate[
                "paper_exact_promotion_status"
            ],
            "blocking_inputs": reproduction_gate["blocking_inputs"],
            "proxy_inputs": reproduction_gate["proxy_inputs"],
            "source_files": _source_records(),
            "paper_source_archive": _artifact_record(
                PROJECT_ROOT
                / "Decentralized_Free_Support_Wasserstein_Barycenter.zip"
            ),
            "compatibility_reference_snapshot": compatibility.get(
                "reference_artifact"
            ),
            "raw_node_metrics_sha256": _sha256(raw_csv_path),
            "figure_derived_from_raw_node_metrics": True,
            "compatibility_gate_passed": compatibility["passed"],
            "artifacts": [_artifact_record(path) for path in artifacts],
        },
    )
    return {
        "status": "complete",
        "output_dir": _project_relative(output_dir),
        "metrics": _project_relative(metrics_path),
        "compatibility_report": _project_relative(compatibility_path),
        "raw_node_metrics": _project_relative(raw_csv_path),
        "figure_png": _project_relative(figure_png),
        "figure_pdf": _project_relative(figure_pdf),
        "manifest": _project_relative(manifest_path),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the node-preserving Cooperative-DRO and Dec-WBDRO appendix diagnostic."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/wbdro_nodewise_consensus.yaml"),
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-parallel", type=int, default=1)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    config_path = _resolve_project_path(args.config)
    summary = run(
        config_path=config_path,
        output_dir_override=args.output_dir,
        max_parallel=args.max_parallel,
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
