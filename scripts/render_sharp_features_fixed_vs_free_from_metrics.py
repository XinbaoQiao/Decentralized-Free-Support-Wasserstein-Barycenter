from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

import run_sharp_features_fixed_vs_free as sharp_runner


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METRICS = (
    PROJECT_ROOT
    / "outputs"
    / "sharp_features_fixed_vs_free_formal_1024"
    / "sharp_features_fixed_vs_free_metrics.json"
)
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "sharp_features_fixed_vs_free_formal_1024.yaml"
DEFAULT_OUTPUT_DIR = DEFAULT_METRICS.parent

DISPLAYED_INPUT_INDICES = tuple(range(1024))
EXPECTED_AGENT_COUNT = 1024
FIXED_CMAP = "Reds"
INPUT_LINE_COLOR = "#111827"
FREE_ATOM_COLOR = "#ff1f1f"

def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return payload


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_json(payload: Any) -> str:
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _sha256_array(values: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(resolved)


def _scientific_config(config: dict[str, Any]) -> dict[str, Any]:
    normalized = deepcopy(config)
    normalized.pop("output_dir", None)
    normalized.pop("visualization", None)
    return normalized


def _validate_config_contract(
    *,
    formal_config: dict[str, Any],
    source_metrics: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    if str(source_metrics.get("claim_tier", "")) != "reproduction_variant":
        raise ValueError("source metrics claim tier must be reproduction_variant")
    resolved_formal = sharp_runner._resolve_config(formal_config)
    resolved_source = source_metrics.get("resolved_config")
    if not isinstance(resolved_source, dict):
        raise ValueError("source metrics do not contain a resolved_config object")

    if int(dict(resolved_formal.get("line", {})).get("num_agents", -1)) != EXPECTED_AGENT_COUNT:
        raise ValueError("formal config must contain exactly 1024 agents")
    if int(dict(resolved_source.get("line", {})).get("num_agents", -1)) != EXPECTED_AGENT_COUNT:
        raise ValueError("source metrics must contain exactly 1024 agents")
    if "num_source_templates" in dict(resolved_formal.get("line", {})):
        raise ValueError("formal config must not replace independent agents with source templates")
    if "num_source_templates" in dict(resolved_source.get("line", {})):
        raise ValueError("source metrics must not contain the rejected source-template contract")

    formal_comparable = _scientific_config(resolved_formal)
    source_comparable = _scientific_config(resolved_source)
    if formal_comparable != source_comparable:
        raise ValueError(
            "current formal config does not match the source metrics resolved config "
            "after excluding only output_dir and visualization"
        )

    visualization = dict(resolved_formal.get("visualization", {}))
    expected_visualization = {
        "cmap": FIXED_CMAP,
        "result_color": FREE_ATOM_COLOR,
        "source_line_color": INPUT_LINE_COLOR,
        "source_line_selection": "first",
    }
    actual_visualization = {key: visualization.get(key) for key in expected_visualization}
    if int(visualization.get("source_line_max_count", 0)) < EXPECTED_AGENT_COUNT:
        raise ValueError(
            "formal render-only source_line_max_count must be at least the expected agent count"
        )
    if actual_visualization != expected_visualization:
        raise ValueError(
            f"formal render-only visualization contract mismatch: expected {expected_visualization}, "
            f"got {actual_visualization}"
        )
    expected_rounds = {"fixed": 1000, "free": 10, "centralized": 10}
    if visualization.get("display_rounds") != expected_rounds:
        raise ValueError(
            f"formal visualization display rounds must be {expected_rounds}, "
            f"got {visualization.get('display_rounds')}"
        )

    render_config = deepcopy(resolved_formal)
    return resolved_formal, render_config


def _rebuild_and_validate_dataset(
    *,
    render_config: dict[str, Any],
    source_metrics: dict[str, Any],
) -> tuple[Any, np.ndarray, np.ndarray]:
    line_payload = source_metrics.get("line")
    if not isinstance(line_payload, dict):
        raise ValueError("source metrics do not contain a line object")
    source_metadata = line_payload.get("metadata")
    if not isinstance(source_metadata, dict):
        raise ValueError("source metrics do not contain line.metadata")
    if int(source_metadata.get("num_agents", -1)) != EXPECTED_AGENT_COUNT:
        raise ValueError("source line metadata does not record 1024 agents")
    source_parameters = source_metadata.get("parameters")
    if not isinstance(source_parameters, dict):
        raise ValueError("source metrics do not contain line.metadata.parameters")

    stored_endpoints = np.asarray(source_parameters.get("endpoints"), dtype=np.float64)
    expected_shape = (EXPECTED_AGENT_COUNT, 2, 2)
    if stored_endpoints.shape != expected_shape:
        raise ValueError(f"stored endpoints must have shape {expected_shape}, got {stored_endpoints.shape}")
    if not np.all(np.isfinite(stored_endpoints)):
        raise ValueError("stored endpoints contain non-finite values")
    if np.unique(stored_endpoints.reshape(EXPECTED_AGENT_COUNT, -1), axis=0).shape[0] != EXPECTED_AGENT_COUNT:
        raise ValueError("stored endpoints repeat source templates instead of representing 1024 independent agents")
    forbidden_template_fields = {
        "source_template_endpoints",
        "agent_template_indices",
        "source_template_assignment",
    }
    if forbidden_template_fields.intersection(source_parameters):
        raise ValueError("source metrics contain the rejected source-template provenance")

    dataset = sharp_runner._build_dataset(render_config)
    rebuilt_parameters = dict(dataset.metadata.get("parameters", {}))
    rebuilt_endpoints = np.asarray(rebuilt_parameters.get("endpoints"), dtype=np.float64)
    if rebuilt_endpoints.shape != expected_shape:
        raise ValueError(f"rebuilt endpoints must have shape {expected_shape}, got {rebuilt_endpoints.shape}")
    if not np.array_equal(rebuilt_endpoints, stored_endpoints):
        difference = float(np.max(np.abs(rebuilt_endpoints - stored_endpoints)))
        raise ValueError(f"rebuilt endpoints differ from source metrics; max absolute difference={difference}")

    displayed_endpoints = stored_endpoints[np.asarray(DISPLAYED_INPUT_INDICES, dtype=np.int64)].copy()
    selected_endpoints = sharp_runner._display_line_endpoints(
        dataset,
        max_count=len(DISPLAYED_INPUT_INDICES),
        selection="first",
    )
    if selected_endpoints is None or not np.array_equal(selected_endpoints, displayed_endpoints):
        raise ValueError("runner display selector does not return all 1024 source endpoint pairs exactly")
    return dataset, stored_endpoints, displayed_endpoints


def _array(payload: dict[str, Any], key: str, *, ndim: int) -> np.ndarray:
    if key not in payload:
        raise ValueError(f"missing required array: {key}")
    values = np.asarray(payload[key], dtype=np.float64)
    if values.ndim != ndim or not np.all(np.isfinite(values)):
        raise ValueError(f"invalid array {key}: expected {ndim} finite dimensions, got {values.shape}")
    return values


def _render_state(source_metrics: dict[str, Any], render_config: dict[str, Any]) -> dict[str, Any]:
    figure_artifacts = source_metrics.get("figure_artifacts")
    if not isinstance(figure_artifacts, dict):
        raise ValueError("source metrics do not contain figure_artifacts")
    methods = source_metrics.get("methods")
    if not isinstance(methods, dict):
        raise ValueError("source metrics do not contain methods")

    display_rounds = source_metrics.get("display_rounds")
    expected_rounds = {"fixed": 1000, "free": 10, "centralized": 10}
    if display_rounds != expected_rounds:
        raise ValueError(f"source display rounds must be {expected_rounds}, got {display_rounds}")

    fixed_grid_shape = sharp_runner._grid_shape(
        render_config["fixed"]["grid_shape"], name="fixed.grid_shape"
    )
    domain = render_config["line"]["domain"]
    fixed_support = sharp_runner._regular_grid_support(domain, fixed_grid_shape)
    fixed_weights = _array(figure_artifacts, "fixed_weights", ndim=1)
    if fixed_weights.shape != (fixed_support.shape[0],):
        raise ValueError("fixed display weights do not match the configured fixed grid")

    free_initial_support = _array(figure_artifacts, "free_initial_support", ndim=2)
    free_support = _array(figure_artifacts, "free_support", ndim=2)
    free_weights = _array(figure_artifacts, "free_weights", ndim=1)
    if free_initial_support.shape != free_support.shape or free_weights.shape != (free_support.shape[0],):
        raise ValueError("free-support display arrays have inconsistent shapes")

    centralized_initial_support = _array(figure_artifacts, "centralized_initial_support", ndim=2)
    centralized_support = _array(figure_artifacts, "centralized_support", ndim=2)
    centralized_weights = _array(figure_artifacts, "centralized_weights", ndim=1)
    if (
        centralized_initial_support.shape != centralized_support.shape
        or centralized_weights.shape != (centralized_support.shape[0],)
    ):
        raise ValueError("centralized display arrays have inconsistent shapes")

    return {
        "domain": domain,
        "fixed_grid_shape": fixed_grid_shape,
        "fixed_support": fixed_support,
        "fixed_weights": fixed_weights,
        "free_initial_support": free_initial_support,
        "free_support": free_support,
        "free_weights": free_weights,
        "centralized_initial_support": centralized_initial_support,
        "centralized_support": centralized_support,
        "centralized_weights": centralized_weights,
    }


def _existing_source_outputs(metrics_path: Path) -> dict[str, dict[str, Any]]:
    candidates = {
        "pdf": metrics_path.parent / "sharp_features_fixed_vs_free.pdf",
        "png": metrics_path.parent / "sharp_features_fixed_vs_free.png",
        "latex_overlay": metrics_path.parent / "sharp_features_fixed_vs_free_linked_figure.tex",
    }
    return {
        name: {
            "path": _display_path(path),
            "sha256": _sha256_file(path),
            "size_bytes": int(path.stat().st_size),
        }
        for name, path in candidates.items()
        if path.is_file()
    }


def _prepare(
    *,
    metrics_path: Path,
    config_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], Any, np.ndarray, np.ndarray, dict[str, Any]]:
    source_metrics = _load_json(metrics_path)
    formal_config = _load_yaml(config_path)
    resolved_formal, render_config = _validate_config_contract(
        formal_config=formal_config,
        source_metrics=source_metrics,
    )
    dataset, stored_endpoints, displayed_endpoints = _rebuild_and_validate_dataset(
        render_config=render_config,
        source_metrics=source_metrics,
    )
    state = _render_state(source_metrics, render_config)
    return source_metrics, resolved_formal, dataset, stored_endpoints, displayed_endpoints, state


def main() -> None:
    global DISPLAYED_INPUT_INDICES, EXPECTED_AGENT_COUNT
    parser = argparse.ArgumentParser(
        description=(
            "Render the completed 1024-agent sharp-feature state without rerunning optimization. "
            "All 1024 independent agent-local line distributions are validated and displayed."
        )
    )
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--expected-agent-count",
        type=int,
        default=1024,
        help="Strict expected agent count for render-only reconstruction.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing render-only outputs in output-dir.")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Rebuild and validate the dataset/endpoints without writing render outputs.",
    )
    args = parser.parse_args()
    if int(args.expected_agent_count) <= 0:
        raise ValueError("--expected-agent-count must be positive")
    EXPECTED_AGENT_COUNT = int(args.expected_agent_count)
    DISPLAYED_INPUT_INDICES = tuple(range(EXPECTED_AGENT_COUNT))

    metrics_path = args.metrics.resolve()
    config_path = args.config.resolve()
    output_dir = args.output_dir.resolve()
    source_metrics, resolved_formal, dataset, stored_endpoints, displayed_endpoints, state = _prepare(
        metrics_path=metrics_path,
        config_path=config_path,
    )

    validation_payload = {
        "agent_count": EXPECTED_AGENT_COUNT,
        "claim_tier": str(source_metrics.get("claim_tier", "")),
        "displayed_input_indices": list(DISPLAYED_INPUT_INDICES),
        "displayed_input_count": len(DISPLAYED_INPUT_INDICES),
        "endpoint_shape": list(stored_endpoints.shape),
        "endpoint_sha256": _sha256_array(stored_endpoints),
        "endpoint_validation": "strict_array_equal",
        "scientific_data_semantics": f"{EXPECTED_AGENT_COUNT}_independent_agent_local_line_distributions",
        "source_metrics": _display_path(metrics_path),
        "source_config": _display_path(config_path),
    }
    if args.validate_only:
        print(json.dumps(validation_payload, indent=2, sort_keys=True))
        return

    prior_source_outputs = _existing_source_outputs(metrics_path)

    expected_outputs = (
        output_dir / "sharp_features_fixed_vs_free.pdf",
        output_dir / "sharp_features_fixed_vs_free.png",
        output_dir / "sharp_features_fixed_vs_free_linked_figure.tex",
        output_dir / "render_provenance.json",
    )
    if not args.overwrite:
        existing = [path for path in expected_outputs if path.exists()]
        if existing:
            listed = ", ".join(_display_path(path) for path in existing)
            raise FileExistsError(f"render-only outputs already exist; use --overwrite to replace them: {listed}")
    output_dir.mkdir(parents=True, exist_ok=True)

    render_config = deepcopy(resolved_formal)
    sharp_runner._save_figure(
        output_dir=output_dir,
        dataset=dataset,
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
        config=render_config,
        metrics=source_metrics,
    )

    rendered_paths = {
        "pdf": output_dir / "sharp_features_fixed_vs_free.pdf",
        "png": output_dir / "sharp_features_fixed_vs_free.png",
        "latex_overlay": output_dir / "sharp_features_fixed_vs_free_linked_figure.tex",
    }
    for path in rendered_paths.values():
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"render output is missing or empty: {path}")

    provenance = {
        "schema_version": 2,
        "artifact_type": "render_only_from_completed_optimization_state",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "claim_tier": str(source_metrics.get("claim_tier", "")),
        "agent_count": EXPECTED_AGENT_COUNT,
        "scientific_data_semantics": f"{EXPECTED_AGENT_COUNT}_independent_agent_local_line_distributions",
        "numeric_optimization_rerun": False,
        "source": {
            "metrics": {
                "path": _display_path(metrics_path),
                "sha256": _sha256_file(metrics_path),
                "size_bytes": int(metrics_path.stat().st_size),
                "resolved_config_sha256": _sha256_json(source_metrics["resolved_config"]),
            },
            "formal_config": {
                "path": _display_path(config_path),
                "sha256": _sha256_file(config_path),
                "size_bytes": int(config_path.stat().st_size),
                "resolved_config_sha256": _sha256_json(resolved_formal),
            },
            "superseded_render_outputs": prior_source_outputs,
        },
        "config_contract": {
            "comparison": "exact_scientific_config_after_excluding_output_dir_and_visualization",
            "reconstruction_agent_count": EXPECTED_AGENT_COUNT,
            "source_templates_used": False,
            "reason": "every agent retains its independently sampled local line distribution",
        },
        "endpoint_validation": {
            "comparison": "numpy.array_equal",
            "shape": list(stored_endpoints.shape),
            "sha256": _sha256_array(stored_endpoints),
            "result": "equal",
        },
        "display": {
            "display_policy": "all_agent_lines",
            "displayed_input_indices": list(DISPLAYED_INPUT_INDICES),
            "displayed_input_count": len(DISPLAYED_INPUT_INDICES),
            "displayed_endpoint_sha256": _sha256_array(displayed_endpoints),
            "all_agent_inputs_used_by_numeric_state": True,
            "all_agent_inputs_displayed": True,
            "fixed_representation": "dense_weight_heatmap",
            "fixed_cmap": FIXED_CMAP,
            "free_representation": "movable_atoms",
            "free_atom_color": FREE_ATOM_COLOR,
            "input_line_color": INPUT_LINE_COLOR,
            "input_line_style_policy": "density_adaptive_preserve_10_line_style",
            "input_line_width": sharp_runner._source_line_display_style(len(DISPLAYED_INPUT_INDICES))[0],
            "input_line_alpha": sharp_runner._source_line_display_style(len(DISPLAYED_INPUT_INDICES))[1],
        },
        "state_provenance": {
            "fixed_weights": "figure_artifacts.fixed_weights",
            "fixed_round": int(source_metrics["figure_artifacts"]["fixed_round"]),
            "free_initial_support": "figure_artifacts.free_initial_support",
            "free_support": "figure_artifacts.free_support",
            "free_weights": "figure_artifacts.free_weights",
            "free_round": int(source_metrics["figure_artifacts"]["free_round"]),
            "centralized_initial_support": "figure_artifacts.centralized_initial_support",
            "centralized_support": "figure_artifacts.centralized_support",
            "centralized_weights": "figure_artifacts.centralized_weights",
            "centralized_round": int(source_metrics["figure_artifacts"]["centralized_round"]),
        },
        "outputs": {
            name: {
                "path": _display_path(path),
                "sha256": _sha256_file(path),
                "size_bytes": int(path.stat().st_size),
            }
            for name, path in rendered_paths.items()
        },
        "renderer": {
            "path": _display_path(Path(__file__)),
            "sha256": _sha256_file(Path(__file__)),
            "delegate": "scripts/run_sharp_features_fixed_vs_free.py::_save_figure",
        },
    }
    provenance_path = output_dir / "render_provenance.json"
    provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True), encoding="utf-8")
    print(
        json.dumps(
            {
                **validation_payload,
                "outputs": {name: _display_path(path) for name, path in rendered_paths.items()},
                "render_provenance": _display_path(provenance_path),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
