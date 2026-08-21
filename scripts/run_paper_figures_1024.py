from __future__ import annotations

"""Recoverable orchestration for the 1024-agent Figure 3/4/6/7 variant.

This script deliberately does not implement any scientific method.  It pins the
four formal configs, applies the Figure 3 seed contract, runs one heavyweight
step at a time, and records validated outputs in an atomic JSON manifest.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = PROJECT_ROOT / "outputs" / "paper_agents_1024" / "paper_figures_1024_manifest.json"
FIGURES = ("figure3", "figure4", "figure6", "figure7")
FIGURE3_SEEDS = (3407, 3419, 3431, 3443, 3457)
FIGURE3_METHODS = (
    "ours_decentralized_free_support_itg",
    "uribe_2018_distributed_agd",
    "dvurechenskii_2018_apdsgd",
    "kroshnin_2019_accelerated_dual",
)
CONFIG_PATHS = {
    "figure3": PROJECT_ROOT / "configs" / "decentralized_baseline_objective_curves_1024.yaml",
    "figure4": PROJECT_ROOT / "configs" / "mnist_fixed_vs_free_formal_1024.yaml",
    "figure6": PROJECT_ROOT / "configs" / "sharp_features_fixed_vs_free_formal_1024.yaml",
    "figure7": PROJECT_ROOT / "configs" / "topology_gossip_convergence_1024.yaml",
}
THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}
MANIFEST_SCHEMA_VERSION = 2
LEGACY_MANIFEST_SCHEMA_VERSION = 1


class SuiteError(RuntimeError):
    """Base class for an intentional suite stop."""


class ConfigContractError(SuiteError):
    """A formal config no longer matches the frozen 1024-agent contract."""


class LoadGuardError(SuiteError):
    """The host load is above the authorized launch threshold."""


class ExistingArtifactError(SuiteError):
    """A step would overwrite an existing or partial result."""


class ArtifactValidationError(SuiteError):
    """A purportedly complete artifact does not prove step completion."""


class StepExecutionError(SuiteError):
    """A child command failed or did not create its promised artifacts."""


Validator = Callable[["Step"], None]
CommandRunner = Callable[[Sequence[str], Path, Mapping[str, str], Path], int]


class Step:
    __slots__ = ("step_id", "figure", "command", "artifacts", "validator", "protected_dir", "description")

    def __init__(
        self,
        *,
        step_id: str,
        figure: str,
        command: tuple[str, ...],
        artifacts: tuple[Path, ...],
        validator: Validator,
        protected_dir: Path | None = None,
        description: str = "",
    ) -> None:
        self.step_id = str(step_id)
        self.figure = str(figure)
        self.command = tuple(command)
        self.artifacts = tuple(artifacts)
        self.validator = validator
        self.protected_dir = protected_dir
        self.description = str(description)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _project_path(value: Any, *, field: str) -> Path:
    path = Path(str(value))
    path = path if path.is_absolute() else PROJECT_ROOT / path
    resolved = path.resolve()
    try:
        resolved.relative_to(PROJECT_ROOT.resolve())
    except ValueError as exc:
        raise ConfigContractError(f"{field} must stay inside the project: {value}") from exc
    return resolved


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        return str(path)


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigContractError(f"missing formal config: {_display_path(path)}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ConfigContractError(f"formal config must contain a YAML mapping: {_display_path(path)}")
    return payload


def _load_all_configs() -> dict[str, dict[str, Any]]:
    # Load all four even for --only so a suite invocation always audits the
    # complete frozen input surface before it can launch a formal child.
    return {figure: _load_yaml(CONFIG_PATHS[figure]) for figure in FIGURES}


def _require_equal(actual: Any, expected: Any, *, field: str) -> None:
    if actual != expected:
        raise ConfigContractError(f"{field} must be {expected!r}, got {actual!r}")


def _validate_configs(configs: Mapping[str, dict[str, Any]]) -> None:
    figure3 = configs["figure3"]
    _require_equal(
        tuple(int(item) for item in dict(figure3.get("seed_sweep", {})).get("seeds", [])),
        FIGURE3_SEEDS,
        field="figure3.seed_sweep.seeds",
    )
    _require_equal(int(dict(figure3.get("measure_setting", {})).get("num_measures", -1)), 1024, field="figure3.measure_setting.num_measures")
    _require_equal(
        str(dict(figure3.get("execution", {})).get("method_schedule", "")),
        "sequential",
        field="figure3.execution.method_schedule",
    )
    figure3_graph = dict(figure3.get("graph", {}))
    _require_equal(
        str(figure3_graph.get("topology", "")),
        "exponential",
        field="figure3.graph.topology",
    )
    if figure3_graph.get("edge_prob") is not None:
        raise ConfigContractError("figure3.graph.edge_prob must remain null for the paper exponential graph")
    baselines = dict(figure3.get("baselines", {}))
    for method_id in FIGURE3_METHODS:
        if not bool(dict(baselines.get(method_id, {})).get("enabled", False)):
            raise ConfigContractError(f"Figure 3 plotted method must be enabled: {method_id}")

    figure4 = configs["figure4"]
    _require_equal(int(dict(figure4.get("dataset", {})).get("num_agents", -1)), 1024, field="figure4.dataset.num_agents")
    graph4 = dict(figure4.get("graph", {}))
    _require_equal(str(graph4.get("topology", "")), "erdos_renyi", field="figure4.graph.topology")
    if not math.isclose(float(graph4.get("edge_prob", -1.0)), 0.2, rel_tol=0.0, abs_tol=1.0e-15):
        raise ConfigContractError("figure4.graph.edge_prob must be 0.2")
    checkpoints = dict(dict(figure4.get("run", {})).get("checkpoints", {}))
    _require_equal(
        [int(item) for item in checkpoints.get("fixed_support", [])],
        [0, 100, 1000, 5000],
        field="figure4.run.checkpoints.fixed_support",
    )
    _require_equal(
        [int(item) for item in checkpoints.get("free_support", [])][:4],
        [0, 1, 3, 5],
        field="figure4.run.checkpoints.free_support[:4]",
    )

    figure6 = configs["figure6"]
    figure6_line = dict(figure6.get("line", {}))
    _require_equal(int(figure6_line.get("num_agents", -1)), 1024, field="figure6.line.num_agents")
    figure6_visualization = dict(figure6.get("visualization", {}))
    _require_equal(
        int(figure6_visualization.get("source_line_max_count", -1)),
        1024,
        field="figure6.visualization.source_line_max_count",
    )
    _require_equal(
        str(figure6_visualization.get("source_line_selection", "")),
        "first",
        field="figure6.visualization.source_line_selection",
    )

    figure7 = configs["figure7"]
    _require_equal(int(dict(figure7.get("line", {})).get("num_agents", -1)), 1024, field="figure7.line.num_agents")

    for figure, config in configs.items():
        if not str(config.get("output_dir", "")).strip():
            raise ConfigContractError(f"{figure}.output_dir must be non-empty")
        _project_path(config.get("output_dir", ""), field=f"{figure}.output_dir")


def _read_json_mapping(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactValidationError(f"invalid JSON artifact {_display_path(path)}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ArtifactValidationError(f"JSON artifact must contain an object: {_display_path(path)}")
    return payload


def _read_yaml_mapping(path: Path) -> dict[str, Any]:
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ArtifactValidationError(f"invalid YAML artifact {_display_path(path)}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ArtifactValidationError(f"YAML artifact must contain a mapping: {_display_path(path)}")
    return payload


def _require_png(path: Path) -> None:
    if path.stat().st_size <= 100 or path.read_bytes()[:8] != b"\x89PNG\r\n\x1a\n":
        raise ArtifactValidationError(f"invalid PNG artifact: {_display_path(path)}")


def _require_pdf(path: Path) -> None:
    data = path.read_bytes()
    if len(data) <= 100 or not data.startswith(b"%PDF-") or b"%%EOF" not in data[-2048:]:
        raise ArtifactValidationError(f"invalid PDF artifact: {_display_path(path)}")


def _require_nonempty_text(path: Path, *, contains: str | None = None) -> None:
    text = path.read_text(encoding="utf-8")
    if not text.strip() or (contains is not None and contains not in text):
        raise ArtifactValidationError(f"invalid text artifact: {_display_path(path)}")


def _finite_nonnegative(value: Any, *, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ArtifactValidationError(f"{field} must be a finite nonnegative number") from exc
    if not math.isfinite(number) or number < 0.0:
        raise ArtifactValidationError(f"{field} must be a finite nonnegative number")
    return number


def _validate_figure3_seed(step: Step, *, seed: int, metrics_path: Path, resolved_path: Path) -> None:
    metrics = _read_json_mapping(metrics_path)
    config = dict(metrics.get("resolved_config", {}))
    if not config:
        raise ArtifactValidationError(f"{step.step_id}: metrics missing resolved_config")
    expected_seeds = {
        "seed": seed,
        "measure_setting.data_seed": seed,
        "measure_setting.train_sample_seed": seed + 1,
        "measure_setting.eval_sample_seed": seed + 2,
        "graph.seed": seed + 20,
    }
    actual_seeds = {
        "seed": int(config.get("seed", -1)),
        "measure_setting.data_seed": int(dict(config.get("measure_setting", {})).get("data_seed", -1)),
        "measure_setting.train_sample_seed": int(dict(config.get("measure_setting", {})).get("train_sample_seed", -1)),
        "measure_setting.eval_sample_seed": int(dict(config.get("measure_setting", {})).get("eval_sample_seed", -1)),
        "graph.seed": int(dict(config.get("graph", {})).get("seed", -1)),
    }
    if actual_seeds != expected_seeds:
        raise ArtifactValidationError(f"{step.step_id}: Figure 3 seed contract mismatch: {actual_seeds}")
    if int(dict(config.get("measure_setting", {})).get("num_measures", -1)) != 1024:
        raise ArtifactValidationError(f"{step.step_id}: expected 1024 measures")
    if str(dict(config.get("execution", {})).get("method_schedule", "")) != "sequential":
        raise ArtifactValidationError(f"{step.step_id}: method_schedule must be sequential")
    runs = [item for item in metrics.get("runs", []) if isinstance(item, dict)]
    method_ids = [str(item.get("method_id")) for item in runs]
    if tuple(method_ids[: len(FIGURE3_METHODS)]) != FIGURE3_METHODS:
        raise ArtifactValidationError(f"{step.step_id}: plotted methods were not run in the frozen sequential order")
    by_id = {str(item.get("method_id")): item for item in runs}
    for method_id in FIGURE3_METHODS:
        run = by_id.get(method_id)
        if run is None:
            raise ArtifactValidationError(f"{step.step_id}: missing plotted method {method_id}")
        _finite_nonnegative(dict(run.get("runtime", {})).get("total_seconds"), field=f"{method_id}.runtime.total_seconds")
        trajectory = dict(run.get("trajectory", {}))
        if not trajectory.get("rounds") or not trajectory.get("objective_values"):
            raise ArtifactValidationError(f"{step.step_id}: missing trajectory for {method_id}")
    resolved = _read_yaml_mapping(resolved_path)
    if int(resolved.get("seed", -1)) != seed or int(dict(resolved.get("graph", {})).get("seed", -1)) != seed + 20:
        raise ArtifactValidationError(f"{step.step_id}: resolved_config.yaml seed mismatch")


def _validate_figure3_timing_seed(step: Step, *, seed: int, metrics_path: Path, resolved_path: Path) -> None:
    _validate_figure3_seed(step, seed=seed, metrics_path=metrics_path, resolved_path=resolved_path)
    metrics = _read_json_mapping(metrics_path)
    config = dict(metrics.get("resolved_config", {}))
    convergence = dict(dict(config.get("budget", {})).get("convergence", {}))
    expected = {
        "enabled": True,
        "metric": "objective_change",
        "tolerance": 1.0e-5,
        "patience": 5,
        "min_rounds": 20,
    }
    actual = {
        "enabled": bool(convergence.get("enabled", False)),
        "metric": str(convergence.get("metric", "")),
        "tolerance": float(convergence.get("tolerance", float("nan"))),
        "patience": int(convergence.get("patience", -1)),
        "min_rounds": int(convergence.get("min_rounds", -1)),
    }
    if actual != expected:
        raise ArtifactValidationError(f"{step.step_id}: convergence timing policy mismatch: {actual}")
    if bool(dict(dict(config.get("baselines", {})).get("baheri_2025_log_gossip_sinkhorn", {})).get("enabled", True)):
        raise ArtifactValidationError(f"{step.step_id}: omitted Baheri method must be disabled for timing")
    if dict(metrics.get("thread_environment", {})) != THREAD_ENV:
        raise ArtifactValidationError(f"{step.step_id}: timing thread environment mismatch")
    by_id = {str(item.get("method_id")): item for item in metrics.get("runs", []) if isinstance(item, dict)}
    for method_id in FIGURE3_METHODS:
        extra = dict(dict(by_id.get(method_id, {})).get("extra", {}))
        if not bool(extra.get("converged", False)):
            raise ArtifactValidationError(f"{step.step_id}: {method_id} did not converge")
        if str(extra.get("stopping_reason", "")) != "objective_change_tolerance":
            raise ArtifactValidationError(f"{step.step_id}: {method_id} used the wrong stopping reason")
        completed_rounds = int(extra.get("completed_rounds", -1))
        if completed_rounds < 20 or completed_rounds > 500:
            raise ArtifactValidationError(f"{step.step_id}: invalid convergence round for {method_id}")


def _validate_figure3_plot(step: Step, *, summary_path: Path, png_path: Path, pdf_path: Path, tex_path: Path) -> None:
    summary = _read_json_mapping(summary_path)
    if int(summary.get("num_seeds", -1)) != 5 or tuple(int(item) for item in summary.get("seeds", [])) != FIGURE3_SEEDS:
        raise ArtifactValidationError("Figure 3 aggregate must contain exactly the five frozen seeds")
    definition = dict(summary.get("convergence_definition", {}))
    if definition != {
        "metric": "stable_relative_gap_to_run_minimum",
        "relative_gap": 1.0e-3,
        "stability_requirement": "all subsequent rounds remain within the neighborhood",
        "reference_horizon_rounds": 500,
    }:
        raise ArtifactValidationError("Figure 3 convergence timing definition mismatch")
    if dict(summary.get("timing_thread_environment", {})) != THREAD_ENV:
        raise ArtifactValidationError("Figure 3 timing thread environment mismatch")
    timing_sources = summary.get("convergence_timing_source_metrics", [])
    if len(timing_sources) != 5:
        raise ArtifactValidationError("Figure 3 aggregate needs five convergence timing sources")
    methods = dict(summary.get("methods", {}))
    for method_id in FIGURE3_METHODS:
        method = dict(methods.get(method_id, {}))
        samples = method.get("convergence_time_samples_seconds", [])
        rounds = method.get("convergence_round_samples", [])
        if len(samples) != 5 or len(rounds) != 5:
            raise ArtifactValidationError(f"Figure 3 convergence timing summary needs five samples for {method_id}")
        for index, value in enumerate(samples):
            _finite_nonnegative(value, field=f"{method_id}.convergence_time_samples_seconds[{index}]")
        if any(int(round_value) < 1 or int(round_value) > 500 for round_value in rounds):
            raise ArtifactValidationError(f"Figure 3 invalid stable convergence rounds for {method_id}")
        for field in (
            "convergence_communication_bytes_samples",
            "convergence_communication_scalars_samples",
            "convergence_compute_cost_entries_samples",
        ):
            resource_samples = method.get(field, [])
            if len(resource_samples) != 5:
                raise ArtifactValidationError(f"Figure 3 {field} needs five samples for {method_id}")
            for index, value in enumerate(resource_samples):
                _finite_nonnegative(value, field=f"{method_id}.{field}[{index}]")
    _require_png(png_path)
    _require_pdf(pdf_path)
    _require_nonempty_text(tex_path, contains="BaselineObjectiveLegend")


def _validate_figure4_run(step: Step, *, metrics_path: Path, round_manifest_path: Path, png_path: Path) -> None:
    metrics = _read_json_mapping(metrics_path)
    dataset = dict(metrics.get("dataset", {}))
    graph = dict(metrics.get("graph", {}))
    if int(dataset.get("num_agents", -1)) != 1024:
        raise ArtifactValidationError("Figure 4 metrics do not contain 1024 agents")
    if str(graph.get("topology", "")) != "erdos_renyi" or not math.isclose(float(graph.get("edge_prob", -1.0)), 0.2, rel_tol=0.0, abs_tol=1.0e-15):
        raise ArtifactValidationError("Figure 4 metrics do not use the paper ER(p=0.2) graph")
    methods = dict(metrics.get("methods", {}))
    for method_id, expected_rounds, expected_support in (
        ("fixed_support", 5000, 784),
        ("fixed_78", 5000, 78),
        ("free_support", 100, 78),
    ):
        method = dict(methods.get(method_id, {}))
        if int(method.get("rounds", -1)) != expected_rounds:
            raise ArtifactValidationError(f"Figure 4 missing completed {method_id} result")
        if int(method.get("support_count", -1)) != expected_support:
            raise ArtifactValidationError(f"Figure 4 support count mismatch for {method_id}")
    round_manifest = _read_json_mapping(round_manifest_path)
    if str(round_manifest.get("storage_mode", "")) != "checkpoint_only":
        raise ArtifactValidationError("Figure 4 round data must use checkpoint_only storage")
    expected_checkpoints = {
        "fixed_support": [0, 100, 1000, 5000],
        "fixed_78": [0, 100, 1000, 5000],
        "free_support": [0, 1, 3, 5, 100],
    }
    required_group_files = {
        "fixed_support": ("support", "initial_node_weights", "consensus_weights"),
        "fixed_78": ("support", "initial_node_weights", "consensus_weights"),
        "free_support": ("initial_support", "weights", "consensus_support"),
    }
    for group, expected_rounds in expected_checkpoints.items():
        group_payload = round_manifest.get(group)
        if not isinstance(group_payload, dict):
            raise ArtifactValidationError(f"Figure 4 round manifest missing {group}")
        if [int(item) for item in group_payload.get("checkpoint_rounds", [])] != expected_rounds:
            raise ArtifactValidationError(f"Figure 4 checkpoint contract mismatch for {group}")
        for key in required_group_files[group]:
            referenced_path = round_manifest_path.parent / str(group_payload.get(key, ""))
            if not referenced_path.is_file() or referenced_path.stat().st_size == 0:
                raise ArtifactValidationError(f"Figure 4 round data missing {group}.{key}")
    _require_png(png_path)


def _validate_figure4_render(step: Step, *, png_path: Path, pdf_path: Path) -> None:
    _require_png(png_path)
    _require_pdf(pdf_path)


def _validate_figure6(
    step: Step,
    *,
    metrics_path: Path,
    resolved_path: Path,
) -> None:
    metrics = _read_json_mapping(metrics_path)
    resolved = dict(metrics.get("resolved_config", {}))
    line_config = dict(resolved.get("line", {}))
    if int(line_config.get("num_agents", -1)) != 1024:
        raise ArtifactValidationError("Figure 6 metrics do not contain 1024 agents")
    if "num_source_templates" in line_config:
        raise ArtifactValidationError("Figure 6 resolved metrics contain the rejected source-template contract")
    if str(line_config.get("endpoint_sampler", "")) != "independent_uniform":
        raise ArtifactValidationError("Figure 6 must use independent-uniform agent line endpoints")

    line_payload = dict(metrics.get("line", {}))
    line_metadata = dict(line_payload.get("metadata", {}))
    if int(line_metadata.get("num_agents", -1)) != 1024:
        raise ArtifactValidationError("Figure 6 dataset metadata must record 1024 agents")
    parameters = dict(line_metadata.get("parameters", {}))
    try:
        endpoints = np.asarray(parameters.get("endpoints"), dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ArtifactValidationError("Figure 6 agent endpoint provenance is malformed") from exc
    if endpoints.shape != (1024, 2, 2):
        raise ArtifactValidationError("Figure 6 must record one independent endpoint pair for every agent")
    if not np.all(np.isfinite(endpoints)):
        raise ArtifactValidationError("Figure 6 agent endpoints must be finite")
    if np.unique(endpoints.reshape(1024, -1), axis=0).shape[0] != 1024:
        raise ArtifactValidationError("Figure 6 agent endpoint pairs must be independently sampled, not repeated templates")
    forbidden_template_fields = {
        "source_template_endpoints",
        "agent_template_indices",
        "source_template_assignment",
    }
    if forbidden_template_fields.intersection(parameters):
        raise ArtifactValidationError("Figure 6 must not replace 1024 agent distributions with shared templates")
    line_sampler = dict(parameters.get("line_sampler", {}))
    if str(line_sampler.get("endpoint_distribution", "")) != "independent_uniform":
        raise ArtifactValidationError("Figure 6 endpoint distribution provenance is not independent_uniform")
    if str(line_sampler.get("sample_distribution", "")) != "uniform_segment_parameter":
        raise ArtifactValidationError("Figure 6 local line-measure sampling provenance is invalid")

    resolved_artifact = _read_yaml_mapping(resolved_path)
    artifact_line = dict(resolved_artifact.get("line", {}))
    if int(artifact_line.get("num_agents", -1)) != 1024:
        raise ArtifactValidationError("Figure 6 resolved_config.yaml does not freeze 1024 agents")
    if "num_source_templates" in artifact_line:
        raise ArtifactValidationError("Figure 6 resolved_config.yaml must not contain source-template reuse")
    if str(metrics.get("claim_tier", "")) != "reproduction_variant":
        raise ArtifactValidationError("Figure 6 claim tier must be reproduction_variant")
    display_rounds = dict(metrics.get("display_rounds", {}))
    if display_rounds != {"fixed": 1000, "free": 10, "centralized": 10}:
        raise ArtifactValidationError("Figure 6 display rounds do not match the paper artifact")


def _validate_figure6_render(
    step: Step,
    *,
    metrics_path: Path,
    config_path: Path,
    provenance_path: Path,
    png_path: Path,
    pdf_path: Path,
    tex_path: Path,
) -> None:
    provenance = _read_json_mapping(provenance_path)
    if int(provenance.get("schema_version", -1)) != 2:
        raise ArtifactValidationError("Figure 6 render provenance must use schema version 2")
    if str(provenance.get("artifact_type", "")) != "render_only_from_completed_optimization_state":
        raise ArtifactValidationError("Figure 6 render must come from the completed optimization state")
    if str(provenance.get("claim_tier", "")) != "reproduction_variant":
        raise ArtifactValidationError("Figure 6 render claim tier must be reproduction_variant")
    if int(provenance.get("agent_count", -1)) != 1024:
        raise ArtifactValidationError("Figure 6 render provenance must record 1024 agents")
    if provenance.get("numeric_optimization_rerun") is not False:
        raise ArtifactValidationError("Figure 6 render provenance must state that optimization was not rerun")
    if str(provenance.get("scientific_data_semantics", "")) != (
        "1024_independent_agent_local_line_distributions"
    ):
        raise ArtifactValidationError("Figure 6 render provenance has the wrong data semantics")

    source = dict(provenance.get("source", {}))
    source_metrics = dict(source.get("metrics", {}))
    if str(source_metrics.get("path", "")) != _display_path(metrics_path):
        raise ArtifactValidationError("Figure 6 render provenance points to the wrong metrics")
    if str(source_metrics.get("sha256", "")) != _sha256(metrics_path):
        raise ArtifactValidationError("Figure 6 render provenance metrics hash mismatch")
    source_config = dict(source.get("formal_config", {}))
    if str(source_config.get("path", "")) != _display_path(config_path):
        raise ArtifactValidationError("Figure 6 render provenance points to the wrong formal config")
    if str(source_config.get("sha256", "")) != _sha256(config_path):
        raise ArtifactValidationError("Figure 6 render provenance config hash mismatch")

    contract = dict(provenance.get("config_contract", {}))
    if str(contract.get("comparison", "")) != (
        "exact_scientific_config_after_excluding_output_dir_and_visualization"
    ):
        raise ArtifactValidationError("Figure 6 render did not freeze the scientific configuration")
    if int(contract.get("reconstruction_agent_count", -1)) != 1024:
        raise ArtifactValidationError("Figure 6 render reconstruction did not use 1024 agents")
    if contract.get("source_templates_used") is not False:
        raise ArtifactValidationError("Figure 6 render must not reuse shared source templates")

    endpoint_validation = dict(provenance.get("endpoint_validation", {}))
    if endpoint_validation.get("shape") != [1024, 2, 2]:
        raise ArtifactValidationError("Figure 6 render endpoint validation has the wrong shape")
    if str(endpoint_validation.get("comparison", "")) != "numpy.array_equal":
        raise ArtifactValidationError("Figure 6 render must exactly reconstruct all agent endpoints")
    if str(endpoint_validation.get("result", "")) != "equal":
        raise ArtifactValidationError("Figure 6 render endpoint reconstruction failed")

    display = dict(provenance.get("display", {}))
    if display.get("displayed_input_indices") != list(range(1024)):
        raise ArtifactValidationError("Figure 6 must display all 1024 agent-local input lines")
    if int(display.get("displayed_input_count", -1)) != 1024:
        raise ArtifactValidationError("Figure 6 displayed input-line count must be 1024")
    if str(display.get("display_policy", "")) != "all_agent_lines":
        raise ArtifactValidationError("Figure 6 must use the all-agent-line display policy")
    if display.get("all_1024_inputs_displayed") is not True:
        raise ArtifactValidationError("Figure 6 must explicitly record that all 1024 inputs are displayed")
    if display.get("all_1024_inputs_used_by_numeric_state") is not True:
        raise ArtifactValidationError("Figure 6 numeric state must use all 1024 input measures")
    expected_display = {
        "fixed_representation": "dense_weight_heatmap",
        "fixed_cmap": "Reds",
        "free_representation": "movable_atoms",
        "free_atom_color": "#ff1f1f",
        "input_line_color": "#111827",
    }
    if {key: display.get(key) for key in expected_display} != expected_display:
        raise ArtifactValidationError("Figure 6 fixed/free rendering style is inconsistent")

    state = dict(provenance.get("state_provenance", {}))
    if {
        "fixed_round": int(state.get("fixed_round", -1)),
        "free_round": int(state.get("free_round", -1)),
        "centralized_round": int(state.get("centralized_round", -1)),
    } != {"fixed_round": 1000, "free_round": 10, "centralized_round": 10}:
        raise ArtifactValidationError("Figure 6 render uses the wrong display rounds")

    renderer = dict(provenance.get("renderer", {}))
    renderer_path = PROJECT_ROOT / str(renderer.get("path", ""))
    if renderer_path.resolve() != (
        PROJECT_ROOT / "scripts" / "render_sharp_features_fixed_vs_free_from_metrics.py"
    ).resolve():
        raise ArtifactValidationError("Figure 6 render provenance names the wrong renderer")
    if str(renderer.get("sha256", "")) != _sha256(renderer_path):
        raise ArtifactValidationError("Figure 6 renderer hash mismatch")

    output_paths = {
        "pdf": pdf_path,
        "png": png_path,
        "latex_overlay": tex_path,
    }
    output_records = dict(provenance.get("outputs", {}))
    for name, path in output_paths.items():
        record = dict(output_records.get(name, {}))
        if str(record.get("path", "")) != _display_path(path):
            raise ArtifactValidationError(f"Figure 6 render provenance path mismatch for {name}")
        if int(record.get("size_bytes", -1)) != path.stat().st_size:
            raise ArtifactValidationError(f"Figure 6 render provenance size mismatch for {name}")
        if str(record.get("sha256", "")) != _sha256(path):
            raise ArtifactValidationError(f"Figure 6 render provenance hash mismatch for {name}")
    _require_png(png_path)
    _require_pdf(pdf_path)
    _require_nonempty_text(tex_path, contains="SharpFeatureLinkedFigure")


def _validate_figure7(step: Step, *, metrics_path: Path, resolved_path: Path, png_path: Path, pdf_path: Path) -> None:
    metrics = _read_json_mapping(metrics_path)
    resolved = dict(metrics.get("resolved_config", {}))
    if int(dict(resolved.get("line", {})).get("num_agents", -1)) != 1024:
        raise ArtifactValidationError("Figure 7 metrics do not contain 1024 agents")
    if int(dict(metrics.get("seed_sweep", {})).get("count", -1)) != 5:
        raise ArtifactValidationError("Figure 7 metrics must contain five seed replicates")
    expected_topologies = {"ring", "star", "fully_connected", "grid", "erdos_renyi", "exponential"}
    summaries = [item for item in metrics.get("topology_summary", []) if isinstance(item, dict)]
    if {str(item.get("topology")) for item in summaries} != expected_topologies:
        raise ArtifactValidationError("Figure 7 topology summary is incomplete")
    compact_graph_count = 0
    output_dir = metrics_path.parent.resolve()
    for replicate in metrics.get("topology_replicates", []):
        if not isinstance(replicate, dict):
            raise ArtifactValidationError("Figure 7 topology replicate must be a mapping")
        for result in replicate.get("topology_results", []):
            graph = dict(result.get("graph", {})) if isinstance(result, dict) else {}
            if "adjacency" in graph:
                raise ArtifactValidationError("Figure 7 formal metrics must not inline 1024x1024 adjacency matrices")
            artifact = dict(graph.get("adjacency_artifact", {}))
            relative_path = Path(str(artifact.get("path", "")))
            artifact_path = (output_dir / relative_path).resolve()
            try:
                artifact_path.relative_to(output_dir)
            except ValueError as exc:
                raise ArtifactValidationError("Figure 7 adjacency artifact escaped the output directory") from exc
            if not artifact_path.is_file() or artifact_path.stat().st_size == 0:
                raise ArtifactValidationError(f"missing Figure 7 adjacency artifact: {_display_path(artifact_path)}")
            if str(artifact.get("sha256", "")) != _sha256(artifact_path):
                raise ArtifactValidationError(f"Figure 7 adjacency artifact hash mismatch: {_display_path(artifact_path)}")
            try:
                with np.load(artifact_path, allow_pickle=False) as archive:
                    adjacency = np.asarray(archive[str(artifact.get("array_key", "adjacency"))])
            except (OSError, KeyError, ValueError) as exc:
                raise ArtifactValidationError(
                    f"cannot load Figure 7 adjacency artifact: {_display_path(artifact_path)}"
                ) from exc
            if list(adjacency.shape) != [int(item) for item in artifact.get("shape", [])]:
                raise ArtifactValidationError("Figure 7 adjacency artifact shape mismatch")
            if str(adjacency.dtype) != str(artifact.get("dtype", "")):
                raise ArtifactValidationError("Figure 7 adjacency artifact dtype mismatch")
            compact_graph_count += 1
    if compact_graph_count != 5 * len(expected_topologies):
        raise ArtifactValidationError(
            f"Figure 7 expected 30 compact adjacency artifacts, found {compact_graph_count}"
        )
    _read_yaml_mapping(resolved_path)
    _require_png(png_path)
    _require_pdf(pdf_path)


def _figure3_root(config: Mapping[str, Any]) -> Path:
    configured = _project_path(config["output_dir"], field="figure3.output_dir")
    if configured.name != "run" or configured.parent.name != f"seed_{FIGURE3_SEEDS[0]}":
        raise ConfigContractError(
            "figure3.output_dir must end in "
            f"figure3/seed_{FIGURE3_SEEDS[0]}/run so per-seed outputs remain independent"
        )
    return configured.parent.parent


def _build_steps(configs: Mapping[str, dict[str, Any]], selected: set[str]) -> list[Step]:
    python = sys.executable
    steps: list[Step] = []

    if "figure3" in selected:
        config_path = CONFIG_PATHS["figure3"]
        figure_root = _figure3_root(configs["figure3"])
        metric_paths: list[Path] = []
        timing_metric_paths: list[Path] = []
        for seed in FIGURE3_SEEDS:
            output_dir = figure_root / f"seed_{seed}" / "run"
            metrics_path = output_dir / "baseline_comparison_metrics.json"
            resolved_path = output_dir / "resolved_config.yaml"
            metric_paths.append(metrics_path)
            command = (
                python,
                "scripts/run_decentralized_baseline_comparison.py",
                "--config",
                _display_path(config_path),
                "--output-dir",
                _display_path(output_dir),
                "--override",
                f"seed={seed}",
                "--override",
                f"measure_setting.data_seed={seed}",
                "--override",
                f"measure_setting.train_sample_seed={seed + 1}",
                "--override",
                f"measure_setting.eval_sample_seed={seed + 2}",
                "--override",
                f"graph.seed={seed + 20}",
            )
            steps.append(
                Step(
                    step_id=f"figure3_seed_{seed}",
                    figure="figure3",
                    command=command,
                    artifacts=(metrics_path, resolved_path),
                    validator=lambda step, seed=seed, metrics_path=metrics_path, resolved_path=resolved_path: _validate_figure3_seed(
                        step, seed=seed, metrics_path=metrics_path, resolved_path=resolved_path
                    ),
                    protected_dir=output_dir,
                    description=f"Figure 3 full objective trajectory, seed {seed}",
                )
            )
        for seed in FIGURE3_SEEDS:
            output_dir = figure_root / "convergence_timing" / f"seed_{seed}" / "run"
            metrics_path = output_dir / "baseline_comparison_metrics.json"
            resolved_path = output_dir / "resolved_config.yaml"
            timing_metric_paths.append(metrics_path)
            command = (
                python,
                "scripts/run_decentralized_baseline_comparison.py",
                "--config",
                _display_path(config_path),
                "--output-dir",
                _display_path(output_dir),
                "--override",
                f"seed={seed}",
                "--override",
                f"measure_setting.data_seed={seed}",
                "--override",
                f"measure_setting.train_sample_seed={seed + 1}",
                "--override",
                f"measure_setting.eval_sample_seed={seed + 2}",
                "--override",
                f"graph.seed={seed + 20}",
                "--override",
                "budget.convergence.enabled=true",
                "--override",
                "budget.convergence.metric=objective_change",
                "--override",
                "budget.convergence.tolerance=1.0e-5",
                "--override",
                "budget.convergence.patience=5",
                "--override",
                "budget.convergence.min_rounds=20",
                "--override",
                "baselines.baheri_2025_log_gossip_sinkhorn.enabled=false",
            )
            steps.append(
                Step(
                    step_id=f"figure3_timing_seed_{seed}",
                    figure="figure3",
                    command=command,
                    artifacts=(metrics_path, resolved_path),
                    validator=lambda step, seed=seed, metrics_path=metrics_path, resolved_path=resolved_path: _validate_figure3_timing_seed(
                        step, seed=seed, metrics_path=metrics_path, resolved_path=resolved_path
                    ),
                    protected_dir=output_dir,
                    description=f"Figure 3 controlled per-round timing calibration, seed {seed}",
                )
            )
        summary_path = figure_root / "multiseed" / "baseline_objective_multiseed_metrics.json"
        png_path = figure_root / "decentralized_baseline_wb_objective_curves.png"
        pdf_path = png_path.with_suffix(".pdf")
        tex_path = figure_root / "decentralized_baseline_wb_objective_curves_figure.tex"
        plot_command: list[str] = [python, "scripts/plot_decentralized_baseline_objective_curves.py"]
        for metrics_path in metric_paths:
            plot_command.extend(("--metrics", _display_path(metrics_path)))
        for metrics_path in timing_metric_paths:
            plot_command.extend(("--timing-metrics", _display_path(metrics_path)))
        plot_command.extend(
            (
                "--output-dir",
                _display_path(figure_root),
                "--summary-output",
                _display_path(summary_path),
                "--expected-num-seeds",
                "5",
            )
        )
        steps.append(
            Step(
                step_id="figure3_render",
                figure="figure3",
                command=tuple(plot_command),
                artifacts=(summary_path, png_path, pdf_path, tex_path),
                validator=lambda step: _validate_figure3_plot(
                    step,
                    summary_path=summary_path,
                    png_path=png_path,
                    pdf_path=pdf_path,
                    tex_path=tex_path,
                ),
                description="Figure 3 objective convergence plus estimated time-to-convergence panel",
            )
        )

    if "figure4" in selected:
        config = configs["figure4"]
        config_path = CONFIG_PATHS["figure4"]
        output_dir = _project_path(config["output_dir"], field="figure4.output_dir")
        metrics_path = output_dir / "metrics.json"
        round_manifest_path = output_dir / str(dict(config.get("run", {})).get("round_data_dir", "round_data")) / "manifest.json"
        base_png_path = output_dir / "fixed_vs_free_mnist.png"
        steps.append(
            Step(
                step_id="figure4_run",
                figure="figure4",
                command=(python, "scripts/run_mnist_fixed_vs_free.py", "--config", _display_path(config_path)),
                artifacts=(metrics_path, round_manifest_path, base_png_path),
                validator=lambda step: _validate_figure4_run(
                    step,
                    metrics_path=metrics_path,
                    round_manifest_path=round_manifest_path,
                    png_path=base_png_path,
                ),
                protected_dir=output_dir,
                description="Figure 4 MNIST ER(p=0.2) optimization and checkpoint capture",
            )
        )
        snapshot_name = "fixed_vs_free_round_snapshots"
        snapshot_png = output_dir / f"{snapshot_name}.png"
        snapshot_pdf = output_dir / f"{snapshot_name}.pdf"
        steps.append(
            Step(
                step_id="figure4_render",
                figure="figure4",
                command=(
                    python,
                    "scripts/render_mnist_round_snapshots.py",
                    "--output-dir",
                    _display_path(output_dir),
                    "--fixed-rounds",
                    "0,100,1000,5000",
                    "--free-rounds",
                    "0,1,3,5",
                    "--output-name",
                    snapshot_name,
                    "--cmap",
                    "gray_r",
                    "--dpi",
                    "300",
                ),
                artifacts=(snapshot_png, snapshot_pdf),
                validator=lambda step: _validate_figure4_render(step, png_path=snapshot_png, pdf_path=snapshot_pdf),
                description="Figure 4 paper snapshot renderer",
            )
        )

    if "figure6" in selected:
        config = configs["figure6"]
        config_path = CONFIG_PATHS["figure6"]
        output_dir = _project_path(config["output_dir"], field="figure6.output_dir")
        metrics_path = output_dir / "sharp_features_fixed_vs_free_metrics.json"
        resolved_path = output_dir / "resolved_config.yaml"
        png_path = output_dir / "sharp_features_fixed_vs_free.png"
        pdf_path = output_dir / "sharp_features_fixed_vs_free.pdf"
        tex_path = output_dir / "sharp_features_fixed_vs_free_linked_figure.tex"
        provenance_path = output_dir / "render_provenance.json"
        steps.append(
            Step(
                step_id="figure6_run",
                figure="figure6",
                command=(python, "scripts/run_sharp_features_fixed_vs_free.py", "--config", _display_path(config_path)),
                artifacts=(metrics_path, resolved_path),
                validator=lambda step: _validate_figure6(
                    step,
                    metrics_path=metrics_path,
                    resolved_path=resolved_path,
                ),
                protected_dir=output_dir,
                description="Figure 6 1024-agent independent-line numerical optimization",
            )
        )
        steps.append(
            Step(
                step_id="figure6_render",
                figure="figure6",
                command=(
                    python,
                    "scripts/render_sharp_features_fixed_vs_free_from_metrics.py",
                    "--metrics",
                    _display_path(metrics_path),
                    "--config",
                    _display_path(config_path),
                    "--output-dir",
                    _display_path(output_dir),
                    "--overwrite",
                ),
                artifacts=(provenance_path,),
                validator=lambda step: _validate_figure6_render(
                    step,
                    metrics_path=metrics_path,
                    config_path=config_path,
                    provenance_path=provenance_path,
                    png_path=png_path,
                    pdf_path=pdf_path,
                    tex_path=tex_path,
                ),
                description="Figure 6 render-only refresh with all 1024 agent inputs and unified colors",
            )
        )

    if "figure7" in selected:
        config = configs["figure7"]
        config_path = CONFIG_PATHS["figure7"]
        output_dir = _project_path(config["output_dir"], field="figure7.output_dir")
        metrics_path = output_dir / "metrics.json"
        resolved_path = output_dir / "resolved_config.yaml"
        png_path = output_dir / "topology_gossip_convergence.png"
        pdf_path = output_dir / "topology_gossip_convergence.pdf"
        steps.append(
            Step(
                step_id="figure7_run",
                figure="figure7",
                command=(python, "scripts/run_topology_gossip_convergence.py", "--config", _display_path(config_path)),
                artifacts=(metrics_path, resolved_path, png_path, pdf_path),
                validator=lambda step: _validate_figure7(
                    step,
                    metrics_path=metrics_path,
                    resolved_path=resolved_path,
                    png_path=png_path,
                    pdf_path=pdf_path,
                ),
                protected_dir=output_dir,
                description="Figure 7 topology-dependent WB objective gap",
            )
        )

    return steps


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _artifact_records(paths: Sequence[Path]) -> list[dict[str, Any]]:
    return [
        {"path": _display_path(path), "size_bytes": int(path.stat().st_size), "sha256": _sha256(path)}
        for path in paths
    ]


def _step_contract_sha256(step: Step) -> str:
    payload = {
        "step_id": step.step_id,
        "figure": step.figure,
        "command": list(step.command),
        "artifacts": [_display_path(path) for path in step.artifacts],
        "description": step.description,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _entry_matches_step_contract(step: Step, entry: Mapping[str, Any]) -> bool:
    if not entry:
        return False
    recorded_hash = entry.get("contract_sha256")
    if recorded_hash is not None:
        return str(recorded_hash) == _step_contract_sha256(step)
    recorded_artifacts = [
        str(item.get("path")) for item in entry.get("artifacts", []) if isinstance(item, dict)
    ]
    return (
        list(entry.get("command", [])) == list(step.command)
        and recorded_artifacts == [_display_path(path) for path in step.artifacts]
        and str(entry.get("description", "")) == step.description
    )


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _new_manifest(configs: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    now = _utc_now()
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "suite": "paper_figures_1024",
        "claim_tier": "reproduction_variant",
        "created_at": now,
        "updated_at": now,
        "hypothesis": "Changing only the requested agent count preserves the four paper experiment settings; Figure 4 uses the paper ER graph.",
        "decision": "Produce validated 1024-agent variants of Figures 3, 4, 6, and 7 without overwriting prior results.",
        "metric": "Figure-specific objective/visual evidence plus Figure 3 per-method wall-clock time.",
        "stop_condition": "All selected steps have semantically validated, hash-recorded primary artifacts.",
        "figure3_seeds": list(FIGURE3_SEEDS),
        "thread_environment": dict(THREAD_ENV),
        "configs": {
            figure: {
                "path": _display_path(CONFIG_PATHS[figure]),
                "sha256": _sha256(CONFIG_PATHS[figure]),
            }
            for figure in FIGURES
        },
        "steps": {},
    }


def _load_or_create_manifest(path: Path, configs: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    if not path.exists():
        return _new_manifest(configs)
    payload = _read_json_mapping(path)
    if payload.get("suite") != "paper_figures_1024":
        raise ExistingArtifactError(f"refusing incompatible manifest: {_display_path(path)}")
    schema_version = int(payload.get("schema_version", -1))
    if schema_version == LEGACY_MANIFEST_SCHEMA_VERSION:
        payload["schema_version"] = MANIFEST_SCHEMA_VERSION
        payload.setdefault("schema_migrations", []).append(
            {
                "from": LEGACY_MANIFEST_SCHEMA_VERSION,
                "to": MANIFEST_SCHEMA_VERSION,
                "migrated_at": _utc_now(),
                "reason": "add per-step contract hashes for the exact Figure 3 convergence-timing revision",
            }
        )
    elif schema_version != MANIFEST_SCHEMA_VERSION:
        raise ExistingArtifactError(f"refusing incompatible manifest: {_display_path(path)}")
    recorded_configs = dict(payload.get("configs", {}))
    for figure in FIGURES:
        current_hash = _sha256(CONFIG_PATHS[figure])
        recorded_hash = dict(recorded_configs.get(figure, {})).get("sha256")
        if recorded_hash is not None and str(recorded_hash) != current_hash:
            raise ExistingArtifactError(
                f"formal config changed since manifest creation ({figure}); use a new manifest/output set"
            )
    if not isinstance(payload.get("steps", {}), dict):
        raise ExistingArtifactError("manifest.steps must be a JSON object")
    return payload


def _read_load_1m(path: Path = Path("/proc/loadavg")) -> float:
    try:
        first = path.read_text(encoding="utf-8").split()[0]
        value = float(first)
    except (OSError, IndexError, ValueError) as exc:
        raise LoadGuardError(f"cannot read one-minute load average from {path}: {exc}") from exc
    if not math.isfinite(value) or value < 0.0:
        raise LoadGuardError(f"invalid one-minute load average: {value}")
    return value


def _check_load(*, max_load: float, allow_high_load: bool, load_reader: Callable[[], float]) -> float:
    value = float(load_reader())
    if value > float(max_load) and not allow_high_load:
        raise LoadGuardError(
            f"one-minute load average {value:.2f} exceeds --max-load {max_load:.2f}; "
            "no formal child was launched (use --allow-high-load only with explicit authorization)"
        )
    return value


def _default_command_runner(command: Sequence[str], cwd: Path, env: Mapping[str, str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("x", encoding="utf-8") as log_handle:
        process = subprocess.Popen(
            list(command),
            cwd=cwd,
            env=dict(env),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        try:
            assert process.stdout is not None
            for line in process.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log_handle.write(line)
                log_handle.flush()
            return int(process.wait())
        except BaseException:
            # A Ctrl-C must not detach a formal experiment from the manifest.
            # Terminate first, then escalate only if the child ignores it.
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise


def _verify_artifact_set(step: Step) -> None:
    missing = [path for path in step.artifacts if not path.is_file()]
    if missing:
        raise ArtifactValidationError(
            f"{step.step_id}: missing artifacts: {', '.join(_display_path(path) for path in missing)}"
        )
    step.validator(step)


def _verify_recorded_hashes(step: Step, entry: Mapping[str, Any]) -> None:
    recorded = {str(item.get("path")): item for item in entry.get("artifacts", []) if isinstance(item, dict)}
    if not recorded:
        return
    for path in step.artifacts:
        record = recorded.get(_display_path(path))
        if record is None:
            raise ExistingArtifactError(f"{step.step_id}: manifest artifact set changed; refusing resume")
        if str(record.get("sha256")) != _sha256(path) or int(record.get("size_bytes", -1)) != path.stat().st_size:
            raise ExistingArtifactError(f"{step.step_id}: artifact changed since validation: {_display_path(path)}")


def _existing_state(step: Step) -> str:
    exists = [path.is_file() for path in step.artifacts]
    if all(exists):
        return "complete"
    if any(exists):
        return "partial"
    if step.protected_dir is not None and step.protected_dir.exists() and any(step.protected_dir.iterdir()):
        return "partial"
    return "absent"


def _next_log_path(manifest_path: Path, step: Step, entry: Mapping[str, Any]) -> Path:
    attempt = int(entry.get("attempts", 0)) + 1
    return manifest_path.parent / "paper_figures_1024_logs" / f"{step.step_id}.attempt_{attempt}.log"


def execute_steps(
    *,
    steps: Sequence[Step],
    configs: Mapping[str, dict[str, Any]],
    manifest_path: Path,
    max_load: float,
    allow_high_load: bool,
    command_runner: CommandRunner = _default_command_runner,
    load_reader: Callable[[], float] = _read_load_1m,
) -> dict[str, Any]:
    manifest = _load_or_create_manifest(manifest_path, configs)
    manifest["selected_figures"] = list(dict.fromkeys(step.figure for step in steps))
    manifest["load_policy"] = {"max_load": float(max_load), "allow_high_load": bool(allow_high_load)}
    manifest["status"] = "running"
    manifest["updated_at"] = _utc_now()
    _atomic_write_json(manifest_path, manifest)

    child_env = dict(os.environ)
    child_env.update(THREAD_ENV)
    step_entries = manifest["steps"]
    for step in steps:
        prior_entry = dict(step_entries.get(step.step_id, {}))
        contract_sha256 = _step_contract_sha256(step)
        contract_matches = _entry_matches_step_contract(step, prior_entry)
        state = _existing_state(step)
        if state == "complete":
            try:
                _verify_artifact_set(step)
                if contract_matches:
                    _verify_recorded_hashes(step, prior_entry)
            except SuiteError as exc:
                prior_entry.update({"status": "blocked", "last_error": str(exc), "updated_at": _utc_now()})
                step_entries[step.step_id] = prior_entry
                manifest["status"] = "blocked"
                manifest["updated_at"] = _utc_now()
                _atomic_write_json(manifest_path, manifest)
                raise
            if prior_entry and not contract_matches:
                manifest.setdefault("step_contract_migrations", []).append(
                    {
                        "step_id": step.step_id,
                        "previous_command": list(prior_entry.get("command", [])),
                        "previous_description": str(prior_entry.get("description", "")),
                        "previous_artifacts": [
                            dict(item)
                            for item in prior_entry.get("artifacts", [])
                            if isinstance(item, dict)
                        ],
                        "current_contract_sha256": contract_sha256,
                        "migrated_at": _utc_now(),
                        "reason": "validated artifacts adopted under a revised step contract",
                    }
                )
            prior_entry.update(
                {
                    "status": "completed",
                    "last_action": (
                        "resumed"
                        if contract_matches
                        else "adopted_contract_revision" if prior_entry else "adopted"
                    ),
                    "validated_at": _utc_now(),
                    "contract_sha256": contract_sha256,
                    "thread_environment": dict(THREAD_ENV),
                    "command": list(step.command),
                    "description": step.description,
                    "artifacts": _artifact_records(step.artifacts),
                }
            )
            step_entries[step.step_id] = prior_entry
            manifest["updated_at"] = _utc_now()
            _atomic_write_json(manifest_path, manifest)
            print(f"[resume] {step.step_id}: validated artifacts; command skipped", flush=True)
            continue
        if state == "partial":
            error = f"{step.step_id}: partial or unverified output exists; refusing to overwrite it"
            prior_entry.update({"status": "blocked", "last_error": error, "updated_at": _utc_now()})
            step_entries[step.step_id] = prior_entry
            manifest["status"] = "blocked"
            manifest["updated_at"] = _utc_now()
            _atomic_write_json(manifest_path, manifest)
            raise ExistingArtifactError(error)

        try:
            observed_load = _check_load(
                max_load=max_load,
                allow_high_load=allow_high_load,
                load_reader=load_reader,
            )
        except LoadGuardError as exc:
            prior_entry.update({"status": "blocked", "last_error": str(exc), "updated_at": _utc_now()})
            step_entries[step.step_id] = prior_entry
            manifest["status"] = "blocked"
            manifest["updated_at"] = _utc_now()
            _atomic_write_json(manifest_path, manifest)
            raise

        log_path = _next_log_path(manifest_path, step, prior_entry)
        if log_path.exists():
            error = f"refusing to overwrite step log: {_display_path(log_path)}"
            prior_entry.update({"status": "blocked", "last_error": error, "updated_at": _utc_now()})
            step_entries[step.step_id] = prior_entry
            manifest["status"] = "blocked"
            manifest["updated_at"] = _utc_now()
            _atomic_write_json(manifest_path, manifest)
            raise ExistingArtifactError(error)
        attempt = int(prior_entry.get("attempts", 0)) + 1
        entry = {
            **prior_entry,
            "status": "running",
            "attempts": attempt,
            "started_at": _utc_now(),
            "observed_load_1m": observed_load,
            "contract_sha256": contract_sha256,
            "command": list(step.command),
            "description": step.description,
            "log": _display_path(log_path),
            "thread_environment": dict(THREAD_ENV),
            "expected_artifacts": [_display_path(path) for path in step.artifacts],
        }
        step_entries[step.step_id] = entry
        manifest["updated_at"] = _utc_now()
        _atomic_write_json(manifest_path, manifest)
        print(f"[run] {step.step_id}: {' '.join(step.command)}", flush=True)
        try:
            return_code = int(command_runner(step.command, PROJECT_ROOT, child_env, log_path))
            if return_code != 0:
                raise StepExecutionError(f"{step.step_id}: child exited with status {return_code}; see {_display_path(log_path)}")
            _verify_artifact_set(step)
        except BaseException as exc:
            entry.update(
                {
                    "status": "failed",
                    "finished_at": _utc_now(),
                    "last_error": f"{type(exc).__name__}: {exc}",
                }
            )
            manifest["status"] = "failed"
            manifest["updated_at"] = _utc_now()
            _atomic_write_json(manifest_path, manifest)
            raise
        entry.update(
            {
                "status": "completed",
                "last_action": "executed",
                "finished_at": _utc_now(),
                "artifacts": _artifact_records(step.artifacts),
            }
        )
        manifest["updated_at"] = _utc_now()
        _atomic_write_json(manifest_path, manifest)
        print(f"[done] {step.step_id}: validated and recorded", flush=True)
    manifest["status"] = "completed"
    manifest["completed_at"] = _utc_now()
    manifest["updated_at"] = manifest["completed_at"]
    _atomic_write_json(manifest_path, manifest)
    return manifest


def _dry_run_payload(
    *,
    steps: Sequence[Step],
    max_load: float,
    allow_high_load: bool,
    load_reader: Callable[[], float] = _read_load_1m,
) -> dict[str, Any]:
    observed_load = float(load_reader())
    return {
        "dry_run": True,
        "selected_figures": list(dict.fromkeys(step.figure for step in steps)),
        "thread_environment": dict(THREAD_ENV),
        "load_guard": {
            "observed_load_1m": observed_load,
            "max_load": float(max_load),
            "allow_high_load": bool(allow_high_load),
            "would_block_formal_launch": bool(observed_load > float(max_load) and not allow_high_load),
            "note": "dry-run never launches a child and therefore reports, but does not enforce, the load gate",
        },
        "steps": [
            {
                "step_id": step.step_id,
                "figure": step.figure,
                "description": step.description,
                "command": list(step.command),
                "artifacts": [_display_path(path) for path in step.artifacts],
            }
            for step in steps
        ],
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the recoverable 1024-agent Figure 3/4/6/7 reproduction-variant suite."
    )
    parser.add_argument("--dry-run", action="store_true", help="Print the validated plan without creating outputs or launching children.")
    parser.add_argument(
        "--only",
        action="append",
        choices=FIGURES,
        default=None,
        help="Run only this figure (repeat to select more than one). Default: all four figures.",
    )
    parser.add_argument("--max-load", type=float, default=256.0, help="Maximum allowed one-minute load average before each child launch.")
    parser.add_argument(
        "--allow-high-load",
        action="store_true",
        help="Explicitly bypass --max-load. This is recorded in the manifest.",
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Atomic step manifest path inside this project.")
    args = parser.parse_args(argv)
    if not math.isfinite(float(args.max_load)) or float(args.max_load) <= 0.0:
        parser.error("--max-load must be a finite positive number")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        configs = _load_all_configs()
        _validate_configs(configs)
        selected = set(args.only or FIGURES)
        steps = _build_steps(configs, selected)
        manifest_path = _project_path(args.manifest, field="--manifest")
        if args.dry_run:
            print(
                json.dumps(
                    _dry_run_payload(
                        steps=steps,
                        max_load=float(args.max_load),
                        allow_high_load=bool(args.allow_high_load),
                    ),
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        manifest = execute_steps(
            steps=steps,
            configs=configs,
            manifest_path=manifest_path,
            max_load=float(args.max_load),
            allow_high_load=bool(args.allow_high_load),
        )
        print(
            json.dumps(
                {
                    "manifest": _display_path(manifest_path),
                    "selected_figures": manifest["selected_figures"],
                    "status": "completed",
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    except LoadGuardError as exc:
        print(f"load guard: {exc}", file=sys.stderr)
        return 3
    except SuiteError as exc:
        print(f"suite stopped: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
