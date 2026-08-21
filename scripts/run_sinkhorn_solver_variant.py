from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FORMAL_CONFIG = Path("configs/decentralized_baseline_objective_curves_1024.yaml")
BASELINE_RUNNER = Path("scripts/run_decentralized_baseline_comparison.py")
ORCHESTRATOR = Path("scripts/run_sinkhorn_solver_variant.py")
RESULTS_INDEX = Path("outputs/paper_agents_1024/RESULTS_INDEX.json")
DEFAULT_OUTPUT_ROOT = Path("outputs/sinkhorn_solver_variant/figure3")
DEFAULT_SINKHORN_REG = 0.05
SOURCE_SNAPSHOT_DIRNAME = "source_snapshot"
SOURCE_SNAPSHOT_MANIFEST = "snapshot_manifest.json"
SOURCE_SNAPSHOT_LAUNCHER = "launch_frozen_runner.py"
VALIDATION_SNAPSHOT_DIRNAME = "validation_snapshot"
VALIDATION_SNAPSHOT_MANIFEST = "snapshot_manifest.json"
VALIDATION_SNAPSHOT_FILENAME = "run_sinkhorn_solver_variant.py"
SEEDS = (3407, 3419, 3431, 3443, 3457)
OURS_METHOD_ID = "ours_decentralized_free_support_itg"
OTHER_METHODS = (
    "uribe_2018_distributed_agd",
    "dvurechenskii_2018_apdsgd",
    "kroshnin_2019_accelerated_dual",
    "baheri_2025_log_gossip_sinkhorn",
    "zhang_2023_a2dwb",
)
RUNNER_DEFAULT_DISABLED_METHODS = ("zhang_2023_a2dwb",)
THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}
RESOURCE_ENV = {"CUDA_VISIBLE_DEVICES": ""}
EXPECTED_RECORDED_ENV = {**THREAD_ENV, **RESOURCE_ENV}
TIMING_OVERRIDES = (
    "budget.convergence.enabled=true",
    "budget.convergence.metric=objective_change",
    "budget.convergence.tolerance=1.0e-5",
    "budget.convergence.patience=5",
    "budget.convergence.min_rounds=20",
)
EXPECTED_NUMERIC_CONTRACT = {
    "library": "POT",
    "method": "sinkhorn",
    "numItermax": 1000,
    "stopThr": 1.0e-9,
    "warn": True,
    "warmstart": None,
    "dtype": "float64",
    "cost_metric": "sqeuclidean",
    "cost_scaling": "none",
    "marginal_tol": 1.0e-6,
    "fallback_policy": "caller_controlled_allow_emd_fallback_default_true",
    "convergence_policy": "final_error_lt_stopThr_and_niter_lt_numItermax_minus_one",
    "iterations_semantics": "executed_iterations_equals_niter_plus_one",
}
METRICS_FILENAME = "baseline_comparison_metrics.json"
RESOLVED_FILENAME = "resolved_config.yaml"
REQUIRED_RUN_FILES = (
    METRICS_FILENAME,
    RESOLVED_FILENAME,
    "baseline_comparison.csv",
    "baseline_comparison_table.tex",
)
STABLE_RELATIVE_GAP = 1.0e-3
DISPLAY_ROUND = 160


class ContractError(RuntimeError):
    """Raised when an input or result violates the frozen experiment contract."""


@dataclass(frozen=True)
class Job:
    phase: str
    seed: int
    sinkhorn_reg: float
    output_dir: Path
    source_metrics: Path
    command: tuple[str, ...]

    @property
    def job_id(self) -> str:
        return f"{self.phase}_seed_{self.seed}"


@dataclass(frozen=True)
class SourceSnapshot:
    root: Path
    files: Mapping[str, str]
    launcher: Path
    launcher_sha256: str

    def path_for(self, source: Path | str) -> Path:
        return self.root / _relative(_repo_path(source, field="snapshot source"))


@dataclass(frozen=True)
class ValidationSnapshot:
    root: Path
    source: Path
    source_sha256: str


def _repo_path(path: Path | str, *, field: str) -> Path:
    candidate = Path(path)
    resolved = candidate.resolve() if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()
    try:
        resolved.relative_to(PROJECT_ROOT)
    except ValueError as exc:
        raise ContractError(f"{field} must stay inside the project: {candidate}") from exc
    return resolved


def _relative(path: Path | str) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError as exc:
        raise ContractError(f"path is outside the project and cannot be recorded: {resolved}") from exc


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot read valid JSON: {_relative(path)}") from exc
    if not isinstance(payload, dict):
        raise ContractError(f"JSON root must be a mapping: {_relative(path)}")
    return payload


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ContractError(f"cannot read valid YAML: {_relative(path)}") from exc
    if not isinstance(payload, dict):
        raise ContractError(f"YAML root must be a mapping: {_relative(path)}")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_record(path: Path) -> dict[str, Any]:
    return {
        "path": _relative(path),
        "sha256": _sha256(path),
        "size_bytes": int(path.stat().st_size),
    }


def _code_paths() -> list[Path]:
    paths = [_repo_path(BASELINE_RUNNER, field="baseline runner")]
    package_root = PROJECT_ROOT / "src" / "decentralized_wb"
    if package_root.is_dir():
        paths.extend(sorted(package_root.rglob("*.py")))
    return paths


def _code_contract() -> dict[str, str]:
    paths = _code_paths()
    return {_relative(path): _sha256(path) for path in paths}


def _snapshot_inputs() -> list[Path]:
    inputs = [
        _repo_path(FORMAL_CONFIG, field="formal config"),
        _repo_path(RESULTS_INDEX, field="results index"),
        *_code_paths(),
    ]
    orchestrator = _repo_path(ORCHESTRATOR, field="orchestrator")
    if orchestrator.is_file():
        inputs.append(orchestrator)
    package_root = PROJECT_ROOT / "src" / "decentralized_wb"
    if package_root.is_dir():
        inputs.extend(sorted(package_root.rglob("*.py")))
    inputs.extend(_source_path(phase, seed) for phase in ("full", "timing") for seed in SEEDS)
    unique = {path.resolve(): path.resolve() for path in inputs}
    missing = [path for path in unique.values() if not path.is_file()]
    if missing:
        raise ContractError(
            "source snapshot inputs are missing: "
            + ", ".join(_relative(path) for path in missing)
        )
    return sorted(unique.values(), key=_relative)


def _snapshot_input_contract() -> dict[str, str]:
    return {_relative(path): _sha256(path) for path in _snapshot_inputs()}


_FROZEN_RUNNER_LAUNCHER = """\
from __future__ import annotations

import os
from pathlib import Path
import importlib.util
import sys


snapshot_root = Path(__file__).resolve().parent
project_root = Path(os.environ["DWB_FROZEN_PROJECT_ROOT"]).resolve()
snapshot_src = str((snapshot_root / "src").resolve())
live_src = str((project_root / "src").resolve())
sys.path = [entry for entry in sys.path if entry not in {snapshot_src, live_src}]
sys.path.insert(0, snapshot_src)
sys.path.append(live_src)

package_spec = importlib.util.find_spec("decentralized_wb")
package_origin = None if package_spec is None else package_spec.origin
if package_origin is None:
    raise RuntimeError("frozen decentralized_wb package is not importable")
try:
    Path(package_origin).resolve().relative_to(Path(snapshot_src).resolve())
except ValueError as exc:
    raise RuntimeError("decentralized_wb resolved outside the frozen source snapshot") from exc

frozen_runner = snapshot_root / "scripts" / "run_decentralized_baseline_comparison.py"
logical_runner = project_root / "scripts" / "run_decentralized_baseline_comparison.py"
sys.argv = [str(logical_runner), *sys.argv[1:]]
namespace = {
    "__name__": "__main__",
    "__file__": str(logical_runner),
    "__package__": None,
    "__spec__": None,
}
source = frozen_runner.read_text(encoding="utf-8")
exec(compile(source, str(logical_runner), "exec"), namespace)
"""


def _snapshot_member(root: Path, relative: str) -> Path:
    member = (root / relative).resolve()
    try:
        member.relative_to(root.resolve())
    except ValueError as exc:
        raise ContractError(f"source snapshot member escapes its root: {relative}") from exc
    return member


def _load_source_snapshot(output_root: Path) -> SourceSnapshot:
    root = output_root / SOURCE_SNAPSHOT_DIRNAME
    manifest_path = root / SOURCE_SNAPSHOT_MANIFEST
    if not manifest_path.is_file():
        raise ContractError(f"source snapshot manifest is missing: {_relative(manifest_path)}")
    manifest = _read_json(manifest_path)
    if int(manifest.get("schema_version", -1)) != 2:
        raise ContractError("unsupported source snapshot schema")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ContractError("source snapshot manifest has no file contract")
    normalized = {str(path): str(digest) for path, digest in files.items()}
    package_files = manifest.get("package_files")
    if not isinstance(package_files, list) or not package_files:
        raise ContractError("source snapshot manifest has no package closure")
    normalized_package_files = {str(path) for path in package_files}
    recorded_package_files = {
        path
        for path in normalized
        if path.startswith("src/decentralized_wb/") and path.endswith(".py")
    }
    if (
        normalized_package_files != recorded_package_files
        or "src/decentralized_wb/__init__.py" not in normalized_package_files
    ):
        raise ContractError("source snapshot package closure is incomplete")
    for relative, expected in normalized.items():
        if len(expected) != 64:
            raise ContractError(f"invalid source snapshot SHA256: {relative}")
        member = _snapshot_member(root, relative)
        if not member.is_file() or _sha256(member) != expected:
            raise ContractError(f"source snapshot file mismatch: {relative}")
    launcher = root / SOURCE_SNAPSHOT_LAUNCHER
    launcher_sha256 = str(manifest.get("launcher_sha256", ""))
    if (
        len(launcher_sha256) != 64
        or not launcher.is_file()
        or _sha256(launcher) != launcher_sha256
    ):
        raise ContractError("source snapshot launcher mismatch")
    required = {
        _relative(_repo_path(BASELINE_RUNNER, field="baseline runner")),
        _relative(_repo_path(FORMAL_CONFIG, field="formal config")),
        _relative(_repo_path(RESULTS_INDEX, field="results index")),
        *(_relative(_source_path(phase, seed)) for phase in ("full", "timing") for seed in SEEDS),
    }
    missing = required - set(normalized)
    if missing:
        raise ContractError(
            "source snapshot contract is incomplete: " + ", ".join(sorted(missing))
        )
    return SourceSnapshot(
        root=root,
        files=normalized,
        launcher=launcher,
        launcher_sha256=launcher_sha256,
    )


def _create_source_snapshot(output_root: Path) -> SourceSnapshot:
    snapshot_root = output_root / SOURCE_SNAPSHOT_DIRNAME
    if snapshot_root.exists():
        return _load_source_snapshot(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    before = _snapshot_input_contract()
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{SOURCE_SNAPSHOT_DIRNAME}.", dir=output_root)
    )
    try:
        for relative, expected in before.items():
            source = _repo_path(relative, field="source snapshot input")
            destination = _snapshot_member(temporary, relative)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            if _sha256(destination) != expected:
                raise ContractError(f"source changed while being snapshotted: {relative}")
        launcher = temporary / SOURCE_SNAPSHOT_LAUNCHER
        launcher.write_text(_FROZEN_RUNNER_LAUNCHER, encoding="utf-8")
        after = _snapshot_input_contract()
        if after != before:
            raise ContractError("source inputs changed while the formal snapshot was being created")
        _atomic_json(
            temporary / SOURCE_SNAPSHOT_MANIFEST,
            {
                "schema_version": 2,
                "purpose": "immutable runtime inputs for the Figure 3 Sinkhorn solver variant",
                "files": before,
                "package_files": [
                    relative
                    for relative in before
                    if relative.startswith("src/decentralized_wb/")
                    and relative.endswith(".py")
                ],
                "launcher_sha256": _sha256(launcher),
            },
        )
        os.replace(temporary, snapshot_root)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return _load_source_snapshot(output_root)


def _load_validation_snapshot(output_root: Path) -> ValidationSnapshot:
    root = output_root / VALIDATION_SNAPSHOT_DIRNAME
    manifest_path = root / VALIDATION_SNAPSHOT_MANIFEST
    if not manifest_path.is_file():
        raise ContractError(f"validation snapshot manifest is missing: {_relative(manifest_path)}")
    manifest = _read_json(manifest_path)
    if int(manifest.get("schema_version", -1)) != 1:
        raise ContractError("unsupported validation snapshot schema")
    source = root / VALIDATION_SNAPSHOT_FILENAME
    expected = str(manifest.get("source_sha256", ""))
    if len(expected) != 64 or not source.is_file() or _sha256(source) != expected:
        raise ContractError("validation snapshot source mismatch")
    live = _repo_path(ORCHESTRATOR, field="validation orchestrator")
    if not live.is_file() or _sha256(live) != expected:
        raise ContractError(
            "live validation orchestrator differs from the frozen validation snapshot"
        )
    return ValidationSnapshot(root=root, source=source, source_sha256=expected)


def _create_validation_snapshot(output_root: Path) -> ValidationSnapshot:
    root = output_root / VALIDATION_SNAPSHOT_DIRNAME
    if root.exists():
        return _load_validation_snapshot(output_root)
    live = _repo_path(ORCHESTRATOR, field="validation orchestrator")
    if not live.is_file():
        raise ContractError(f"validation orchestrator is missing: {_relative(live)}")
    before = _sha256(live)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{VALIDATION_SNAPSHOT_DIRNAME}.", dir=output_root)
    )
    try:
        destination = temporary / VALIDATION_SNAPSHOT_FILENAME
        shutil.copy2(live, destination)
        if _sha256(destination) != before or _sha256(live) != before:
            raise ContractError("validation orchestrator changed while being snapshotted")
        _atomic_json(
            temporary / VALIDATION_SNAPSHOT_MANIFEST,
            {
                "schema_version": 1,
                "purpose": "frozen post-run validator and aggregator implementation",
                "source_sha256": before,
            },
        )
        os.replace(temporary, root)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return _load_validation_snapshot(output_root)


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def _atomic_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def _source_path(phase: str, seed: int) -> Path:
    if phase == "full":
        return PROJECT_ROOT / f"outputs/paper_agents_1024/figure3/seed_{seed}/run/{METRICS_FILENAME}"
    if phase == "timing":
        return (
            PROJECT_ROOT
            / f"outputs/paper_agents_1024/figure3/convergence_timing/seed_{seed}/run/{METRICS_FILENAME}"
        )
    raise ValueError(f"unknown phase: {phase}")


def _indexed_hash(index: Mapping[str, Any], path: Path) -> str:
    relative = _relative(path)
    figure = dict(dict(index.get("figures", {})).get("figure3", {}))
    for component in dict(figure.get("components", {})).values():
        if not isinstance(component, dict):
            continue
        for artifact in component.get("artifacts", []):
            if isinstance(artifact, dict) and artifact.get("path") == relative:
                if artifact.get("authoritative") is not True:
                    raise ContractError(f"source is not authoritative in RESULTS_INDEX: {relative}")
                expected = str(artifact.get("sha256", ""))
                if len(expected) != 64:
                    raise ContractError(f"source has no valid indexed SHA256: {relative}")
                return expected
    raise ContractError(f"source is not allowlisted in RESULTS_INDEX: {relative}")


def _validate_source_hash(path: Path, index: Mapping[str, Any]) -> str:
    expected = _indexed_hash(index, path)
    actual = _sha256(path)
    if actual != expected:
        raise ContractError(f"authoritative source SHA256 mismatch: {_relative(path)}")
    return actual


def _validated_sinkhorn_reg(value: float) -> float:
    sinkhorn_reg = float(value)
    if not math.isfinite(sinkhorn_reg) or sinkhorn_reg <= 0.0:
        raise ContractError("sinkhorn-reg must be finite and positive")
    return sinkhorn_reg


def build_jobs(
    output_root: Path | str = DEFAULT_OUTPUT_ROOT,
    sinkhorn_reg: float = DEFAULT_SINKHORN_REG,
) -> list[Job]:
    root = _repo_path(output_root, field="output-root")
    tau = _validated_sinkhorn_reg(sinkhorn_reg)
    config = _relative(_repo_path(FORMAL_CONFIG, field="formal config"))
    runner = _relative(_repo_path(BASELINE_RUNNER, field="baseline runner"))
    jobs: list[Job] = []
    for phase in ("full", "timing"):
        for seed in SEEDS:
            output_dir = root / phase / f"seed_{seed}" / "run"
            overrides = [
                f"seed={seed}",
                f"measure_setting.data_seed={seed}",
                f"measure_setting.train_sample_seed={seed + 1}",
                f"measure_setting.eval_sample_seed={seed + 2}",
                f"graph.seed={seed + 20}",
                f"baselines.{OURS_METHOD_ID}.solver=sinkhorn",
                f"evaluation.sinkhorn_reg={tau:.17g}",
            ]
            if phase == "timing":
                overrides.extend(TIMING_OVERRIDES)
            overrides.extend(f"baselines.{method}.enabled=false" for method in OTHER_METHODS)
            command: list[str] = [
                sys.executable,
                runner,
                "--config",
                config,
                "--output-dir",
                _relative(output_dir),
            ]
            for override in overrides:
                command.extend(("--override", override))
            jobs.append(
                Job(
                    phase=phase,
                    seed=seed,
                    sinkhorn_reg=tau,
                    output_dir=output_dir,
                    source_metrics=_source_path(phase, seed),
                    command=tuple(command),
                )
            )
    return jobs


def _delete_path(mapping: dict[str, Any], dotted: str) -> None:
    parts = dotted.split(".")
    current: Any = mapping
    for part in parts[:-1]:
        if not isinstance(current, dict) or part not in current:
            return
        current = current[part]
    if isinstance(current, dict):
        current.pop(parts[-1], None)


def _assert_allowed_config_diff(
    source: Mapping[str, Any],
    variant: Mapping[str, Any],
    *,
    expected_output_dir: Path | None = None,
    expected_sinkhorn_reg: float = DEFAULT_SINKHORN_REG,
) -> None:
    actual_solver = (
        dict(dict(variant.get("baselines", {})).get(OURS_METHOD_ID, {})).get("solver")
    )
    if actual_solver != "sinkhorn":
        raise ContractError("variant must set only the ours local solver to sinkhorn")
    if str(dict(variant.get("evaluation", {})).get("objective_solver", "")).lower() != "emd":
        raise ContractError("variant evaluation.objective_solver must remain emd")
    sinkhorn_reg = dict(variant.get("evaluation", {})).get("sinkhorn_reg")
    if (
        isinstance(sinkhorn_reg, bool)
        or not isinstance(sinkhorn_reg, (int, float))
        or float(sinkhorn_reg) != _validated_sinkhorn_reg(expected_sinkhorn_reg)
    ):
        raise ContractError("variant evaluation.sinkhorn_reg does not match the requested value")
    execution = dict(variant.get("execution", {}))
    if execution.get("method_schedule") != "sequential":
        raise ContractError("variant execution.method_schedule must remain sequential")
    if expected_output_dir is not None:
        configured = _repo_path(str(variant.get("output_dir", "")), field="resolved output_dir")
        if configured != expected_output_dir.resolve():
            raise ContractError("variant resolved output_dir does not match its unique job directory")
    for method in OTHER_METHODS:
        enabled = dict(dict(variant.get("baselines", {})).get(method, {})).get("enabled")
        if enabled is not False:
            raise ContractError(f"execution-pruned method must be disabled: {method}")
    source_copy = copy.deepcopy(dict(source))
    variant_copy = copy.deepcopy(dict(variant))
    allowed = [
        "output_dir",
        f"baselines.{OURS_METHOD_ID}.solver",
        "evaluation.sinkhorn_reg",
    ]
    allowed.extend(f"baselines.{method}.enabled" for method in OTHER_METHODS)
    source_baselines = dict(source.get("baselines", {}))
    variant_baselines = dict(variant.get("baselines", {}))
    for method in RUNNER_DEFAULT_DISABLED_METHODS:
        variant_method = dict(variant_baselines.get(method, {}))
        if method not in source_baselines and variant_method.get("enabled") is False:
            allowed.append(f"baselines.{method}")
    for dotted in allowed:
        _delete_path(source_copy, dotted)
        _delete_path(variant_copy, dotted)
    if source_copy != variant_copy:
        raise ContractError("variant resolved_config differs outside the allowed solver/pruning/output fields")


def _int_alias(audit: Mapping[str, Any], *names: str) -> int:
    present = [audit[name] for name in names if name in audit]
    if not present:
        raise ContractError(f"solver audit is missing aliases: {', '.join(names)}")
    values = [int(value) for value in present]
    if len(set(values)) != 1:
        raise ContractError(f"solver audit aliases disagree: {', '.join(names)}")
    return values[0]


def _normalize_audit_counters(audit: Mapping[str, Any]) -> dict[str, Any]:
    requested = dict(audit.get("solver_requested", audit.get("requested_solver", {})))
    effective = dict(audit.get("effective_solver", audit.get("solver_effective", {})))
    return {
        "solver_requested": {
            "emd": int(requested.get("emd", 0)),
            "sinkhorn": int(requested.get("sinkhorn", 0)),
        },
        "effective_solver": {
            "emd": int(effective.get("emd", 0)),
            "sinkhorn": int(effective.get("sinkhorn", 0)),
        },
        "sinkhorn_calls": int(audit.get("sinkhorn_calls", -1)),
        "sinkhorn_converged": _int_alias(audit, "sinkhorn_converged", "converged_count"),
        "sinkhorn_not_converged": _int_alias(
            audit, "sinkhorn_not_converged", "nonconverged_count"
        ),
        "emd_fallbacks": _int_alias(audit, "emd_fallbacks", "fallback_count"),
    }


def _normalize_audit(audit: Mapping[str, Any]) -> dict[str, Any]:
    numeric = audit.get("numeric_contract")
    if not isinstance(numeric, dict):
        raise ContractError("solver audit must include an explicit numeric_contract")
    raw_scopes = audit.get("scopes")
    if not isinstance(raw_scopes, dict):
        raise ContractError("solver audit must include purpose-scoped counters")
    expected_scopes = (
        "update_local_ot",
        "round_diagnostic",
        "exact_emd_evaluation",
        "unspecified",
    )
    scopes: dict[str, Any] = {}
    for scope in expected_scopes:
        counters = raw_scopes.get(scope)
        if not isinstance(counters, dict):
            raise ContractError(f"solver audit is missing scope: {scope}")
        scopes[scope] = _normalize_audit_counters(counters)
    normalized = _normalize_audit_counters(audit)
    normalized["numeric_contract"] = dict(numeric)
    normalized["scopes"] = scopes
    return normalized


def _require_scope_counts(
    audit: Mapping[str, Any],
    *,
    scope: str,
    requested_emd: int,
    requested_sinkhorn: int,
) -> None:
    scopes = dict(audit.get("scopes", {}))
    counters = dict(scopes.get(scope, {}))
    expected_requested = {
        "emd": int(requested_emd),
        "sinkhorn": int(requested_sinkhorn),
    }
    if counters.get("solver_requested") != expected_requested:
        raise ContractError(f"{scope} requested-solver count mismatch")
    if counters.get("effective_solver") != expected_requested:
        raise ContractError(f"{scope} effective-solver count mismatch")
    if int(counters.get("sinkhorn_calls", -1)) != int(requested_sinkhorn):
        raise ContractError(f"{scope} sinkhorn call count mismatch")
    if int(counters.get("sinkhorn_converged", -1)) != int(requested_sinkhorn):
        raise ContractError(f"{scope} contains non-converged sinkhorn calls")
    if int(counters.get("sinkhorn_not_converged", -1)) != 0:
        raise ContractError(f"{scope} contains non-converged sinkhorn calls")
    if int(counters.get("emd_fallbacks", -1)) != 0:
        raise ContractError(f"{scope} contains forbidden EMD fallbacks")


def _only_ours_run(metrics: Mapping[str, Any]) -> dict[str, Any]:
    runs = [item for item in metrics.get("runs", []) if isinstance(item, dict)]
    if len(runs) != 1 or runs[0].get("method_id") != OURS_METHOD_ID:
        raise ContractError("variant metrics must contain exactly one ours run")
    return dict(runs[0])


def _ours_run(metrics: Mapping[str, Any]) -> dict[str, Any]:
    matches = [
        item
        for item in metrics.get("runs", [])
        if isinstance(item, dict) and item.get("method_id") == OURS_METHOD_ID
    ]
    if len(matches) != 1:
        raise ContractError("metrics must contain exactly one ours run")
    return dict(matches[0])


def validate_variant(
    job: Job,
    index: Mapping[str, Any],
    *,
    source_metrics_path: Path | None = None,
) -> dict[str, Any]:
    source_path = source_metrics_path or job.source_metrics
    expected_source_hash = _indexed_hash(index, job.source_metrics)
    if _sha256(source_path) != expected_source_hash:
        raise ContractError(f"authoritative source SHA256 mismatch: {_relative(job.source_metrics)}")
    missing = [name for name in REQUIRED_RUN_FILES if not (job.output_dir / name).is_file()]
    if missing:
        raise ContractError(f"{job.job_id} is incomplete; missing: {', '.join(missing)}")
    metrics_path = job.output_dir / METRICS_FILENAME
    resolved_path = job.output_dir / RESOLVED_FILENAME
    metrics = _read_json(metrics_path)
    resolved = _read_yaml(resolved_path)
    embedded = metrics.get("resolved_config")
    if not isinstance(embedded, dict) or embedded != resolved:
        raise ContractError(f"{job.job_id} embedded and YAML resolved_config disagree")
    source = _read_json(source_path)
    source_config = source.get("resolved_config")
    if not isinstance(source_config, dict):
        raise ContractError(f"source metrics lacks resolved_config: {_relative(job.source_metrics)}")
    _assert_allowed_config_diff(
        source_config,
        resolved,
        expected_output_dir=job.output_dir,
        expected_sinkhorn_reg=job.sinkhorn_reg,
    )
    if int(resolved.get("seed", -1)) != job.seed:
        raise ContractError(f"{job.job_id} seed mismatch")
    expected_seeds = {
        "data_seed": job.seed,
        "train_sample_seed": job.seed + 1,
        "eval_sample_seed": job.seed + 2,
    }
    setting = dict(resolved.get("measure_setting", {}))
    if {key: int(setting.get(key, -1)) for key in expected_seeds} != expected_seeds:
        raise ContractError(f"{job.job_id} measure seed overrides mismatch")
    if int(dict(resolved.get("graph", {})).get("seed", -1)) != job.seed + 20:
        raise ContractError(f"{job.job_id} graph seed override mismatch")
    if dict(metrics.get("thread_environment", {})) != EXPECTED_RECORDED_ENV:
        raise ContractError(f"{job.job_id} thread environment mismatch")
    run = _only_ours_run(metrics)
    extra = dict(run.get("extra", {}))
    if extra.get("solver") != "sinkhorn":
        raise ContractError(f"{job.job_id} run metadata does not report the sinkhorn solver")
    if extra.get("allow_emd_fallback") is not False:
        raise ContractError(f"{job.job_id} must disable EMD fallback for the sinkhorn run")
    completed_rounds = int(extra.get("completed_rounds", -1))
    num_measures = int(setting.get("num_measures", -1))
    if completed_rounds <= 0 or num_measures <= 0:
        raise ContractError(f"{job.job_id} has invalid completed rounds or measure count")
    if job.phase == "full" and completed_rounds != int(dict(resolved.get("budget", {})).get("rounds", -1)):
        raise ContractError(f"{job.job_id} full run did not complete its frozen round budget")
    if job.phase == "timing":
        convergence = dict(dict(resolved.get("budget", {})).get("convergence", {}))
        expected_convergence = {
            "enabled": True,
            "metric": "objective_change",
            "tolerance": 1.0e-5,
            "patience": 5,
            "min_rounds": 20,
        }
        if convergence != expected_convergence:
            raise ContractError(f"{job.job_id} timing convergence overrides mismatch")
        if not extra.get("converged") or extra.get("stopping_reason") != "objective_change_tolerance":
            raise ContractError(f"{job.job_id} timing run did not satisfy its convergence stop")
    raw_audit = extra.get("ot_solver_audit", extra.get("solver_audit"))
    if not isinstance(raw_audit, dict):
        raise ContractError(f"{job.job_id} missing solver audit")
    audit = _normalize_audit(raw_audit)
    expected_sinkhorn = 2 * num_measures * completed_rounds
    expected_direct_emd = num_measures * completed_rounds
    if audit["sinkhorn_calls"] != expected_sinkhorn:
        raise ContractError(f"{job.job_id} unexpected sinkhorn call count")
    if audit["solver_requested"]["sinkhorn"] != expected_sinkhorn:
        raise ContractError(f"{job.job_id} unexpected requested sinkhorn count")
    if audit["solver_requested"]["emd"] != expected_direct_emd:
        raise ContractError(f"{job.job_id} exact evaluation EMD request count mismatch")
    if audit["effective_solver"]["sinkhorn"] != expected_sinkhorn:
        raise ContractError(f"{job.job_id} did not effectively use sinkhorn for every local call")
    if audit["effective_solver"]["emd"] != expected_direct_emd:
        raise ContractError(f"{job.job_id} exact evaluation effective EMD count mismatch")
    if audit["sinkhorn_converged"] != expected_sinkhorn:
        raise ContractError(f"{job.job_id} contains non-converged sinkhorn calls")
    if audit["sinkhorn_not_converged"] != 0:
        raise ContractError(f"{job.job_id} contains non-converged sinkhorn calls")
    if audit["emd_fallbacks"] != 0:
        raise ContractError(f"{job.job_id} contains forbidden EMD fallbacks")
    if audit["numeric_contract"] != EXPECTED_NUMERIC_CONTRACT:
        raise ContractError(f"{job.job_id} sinkhorn numeric contract is not the frozen contract")
    expected_per_sinkhorn_scope = num_measures * completed_rounds
    _require_scope_counts(
        audit,
        scope="update_local_ot",
        requested_emd=0,
        requested_sinkhorn=expected_per_sinkhorn_scope,
    )
    _require_scope_counts(
        audit,
        scope="round_diagnostic",
        requested_emd=0,
        requested_sinkhorn=expected_per_sinkhorn_scope,
    )
    _require_scope_counts(
        audit,
        scope="exact_emd_evaluation",
        requested_emd=expected_direct_emd,
        requested_sinkhorn=0,
    )
    _require_scope_counts(
        audit,
        scope="unspecified",
        requested_emd=0,
        requested_sinkhorn=0,
    )
    return {
        "job_id": job.job_id,
        "phase": job.phase,
        "seed": job.seed,
        "metrics": _relative(metrics_path),
        "metrics_sha256": _sha256(metrics_path),
        "source_metrics": _relative(job.source_metrics),
        "source_metrics_sha256": _sha256(source_path),
        "completed_rounds": completed_rounds,
        "audit": audit,
    }


def classify_job(
    job: Job,
    index: Mapping[str, Any],
    *,
    source_metrics_path: Path | None = None,
) -> tuple[str, dict[str, Any] | None]:
    if not job.output_dir.exists() or not any(job.output_dir.iterdir()):
        return "run", None
    try:
        validation = validate_variant(
            job,
            index,
            source_metrics_path=source_metrics_path,
        )
    except ContractError as exc:
        raise ContractError(
            f"{job.job_id} output directory is nonempty but incomplete or invalid; "
            f"refusing to overwrite: {exc}"
        ) from exc
    return "resume", validation


def _wait_for_load(max_load: float | None) -> None:
    if max_load is None:
        return
    while os.getloadavg()[0] > max_load:
        time.sleep(0.25)


def _run_job(
    job: Job,
    *,
    log_dir: Path,
    max_load: float | None,
    snapshot: SourceSnapshot,
) -> None:
    _wait_for_load(max_load)
    _load_source_snapshot(snapshot.root.parent)
    job.output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{job.job_id}.log"
    env = os.environ.copy()
    env.update(THREAD_ENV)
    env.update(RESOURCE_ENV)
    env["DWB_FROZEN_PROJECT_ROOT"] = str(PROJECT_ROOT)
    command = _snapshot_command(job, snapshot)
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
            text=True,
        )
    if completed.returncode != 0:
        raise ContractError(f"{job.job_id} failed with exit code {completed.returncode}; see {_relative(log_path)}")
    _load_source_snapshot(snapshot.root.parent)


def _command_for_manifest(command: Sequence[str]) -> list[str]:
    return ["python", *command[1:]]


def _snapshot_command(job: Job, snapshot: SourceSnapshot) -> tuple[str, ...]:
    arguments = list(job.command[2:])
    try:
        config_index = arguments.index("--config") + 1
    except ValueError as exc:
        raise ContractError(f"{job.job_id} command has no --config argument") from exc
    arguments[config_index] = _relative(snapshot.path_for(FORMAL_CONFIG))
    return (
        sys.executable,
        _relative(snapshot.launcher),
        *arguments,
    )


def execute_jobs(
    jobs: Sequence[Job],
    *,
    output_root: Path,
    max_parallel: int,
    max_load: float | None,
) -> dict[str, Any]:
    snapshot = _create_source_snapshot(output_root)
    validation_snapshot = _create_validation_snapshot(output_root)
    index = _read_json(snapshot.path_for(RESULTS_INDEX))
    runner_relative = _relative(_repo_path(BASELINE_RUNNER, field="baseline runner"))
    code_contract = {
        relative: digest
        for relative, digest in snapshot.files.items()
        if relative == runner_relative
        or (relative.startswith("src/decentralized_wb/") and relative.endswith(".py"))
    }
    validations: dict[str, dict[str, Any]] = {}
    pending: list[Job] = []
    for job in jobs:
        frozen_source = snapshot.path_for(job.source_metrics)
        expected_source_hash = _indexed_hash(index, job.source_metrics)
        if _sha256(frozen_source) != expected_source_hash:
            raise ContractError(
                f"frozen authoritative source SHA256 mismatch: {_relative(job.source_metrics)}"
            )
        action, validation = classify_job(
            job,
            index,
            source_metrics_path=frozen_source,
        )
        if action == "resume":
            assert validation is not None
            validations[job.job_id] = validation
        else:
            pending.append(job)
    manifest_path = output_root / "manifest.json"
    manifest: dict[str, Any] = {
        "schema_version": 2,
        "claim_tier": "reproduction-variant",
        "status": "running" if pending else "complete",
        "formal_config": _relative(_repo_path(FORMAL_CONFIG, field="formal config")),
        "frozen_formal_config": _relative(snapshot.path_for(FORMAL_CONFIG)),
        "results_index": _relative(_repo_path(RESULTS_INDEX, field="results index")),
        "frozen_results_index": _relative(snapshot.path_for(RESULTS_INDEX)),
        "code_contract": code_contract,
        "source_snapshot": {
            "path": _relative(snapshot.root),
            "manifest": _relative(snapshot.root / SOURCE_SNAPSHOT_MANIFEST),
            "manifest_sha256": _sha256(snapshot.root / SOURCE_SNAPSHOT_MANIFEST),
            "launcher": _relative(snapshot.launcher),
            "launcher_sha256": snapshot.launcher_sha256,
            "files": dict(snapshot.files),
        },
        "validation_snapshot": {
            "path": _relative(validation_snapshot.root),
            "source": _relative(validation_snapshot.source),
            "source_sha256": validation_snapshot.source_sha256,
        },
        "thread_environment": THREAD_ENV,
        "resource_environment": RESOURCE_ENV,
        "max_parallel": max_parallel,
        "max_load": max_load,
        "sinkhorn_reg": jobs[0].sinkhorn_reg if jobs else DEFAULT_SINKHORN_REG,
        "jobs": [
            {
                "job_id": job.job_id,
                "phase": job.phase,
                "seed": job.seed,
                "output_dir": _relative(job.output_dir),
                "source_metrics": _relative(job.source_metrics),
                "logical_command": _command_for_manifest(job.command),
                "command": _command_for_manifest(_snapshot_command(job, snapshot)),
                "status": "resumed" if job.job_id in validations else "pending",
            }
            for job in jobs
        ],
    }
    _atomic_json(manifest_path, manifest)
    failures: list[BaseException] = []
    with ThreadPoolExecutor(max_workers=max_parallel) as pool:
        future_jobs = {
            pool.submit(
                _run_job,
                job,
                log_dir=output_root / "logs",
                max_load=max_load,
                snapshot=snapshot,
            ): job
            for job in pending
        }
        for future in as_completed(future_jobs):
            job = future_jobs[future]
            try:
                future.result()
                validations[job.job_id] = validate_variant(
                    job,
                    index,
                    source_metrics_path=snapshot.path_for(job.source_metrics),
                )
            except BaseException as exc:  # retain every subprocess result in the final manifest
                failures.append(exc)
    for item in manifest["jobs"]:
        job_id = item["job_id"]
        if job_id in validations:
            item["status"] = "validated"
            item["validation"] = validations[job_id]
        else:
            item["status"] = "failed"
    manifest["status"] = "failed" if failures else "complete"
    _load_source_snapshot(output_root)
    _load_validation_snapshot(output_root)
    _atomic_json(manifest_path, manifest)
    if failures:
        raise ContractError("; ".join(str(exc) for exc in failures))
    return manifest


def stable_round(
    rounds: ArrayLike,
    values: ArrayLike,
    relative_gap: float = STABLE_RELATIVE_GAP,
) -> int | None:
    round_array = np.asarray(rounds, dtype=np.float64)
    value_array = np.asarray(values, dtype=np.float64)
    if round_array.ndim != 1 or round_array.shape != value_array.shape or round_array.size == 0:
        raise ContractError("stable-round inputs must be nonempty one-dimensional arrays of equal length")
    if not np.all(np.isfinite(round_array)) or not np.all(np.isfinite(value_array)):
        raise ContractError("stable-round inputs must be finite")
    best = float(np.min(value_array))
    scale = max(abs(best), np.finfo(np.float64).eps)
    within = (value_array - best) / scale <= float(relative_gap)
    stable_from = np.logical_and.accumulate(within[::-1])[::-1]
    hits = np.flatnonzero(stable_from)
    return int(round_array[int(hits[0])]) if hits.size else None


def _ours_trajectory(metrics: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    run = _ours_run(metrics)
    trajectory = dict(run.get("trajectory", {}))
    rounds = [int(value) for value in trajectory.get("rounds", [])]
    values = [float(value) for value in trajectory.get("objective_values", [])]
    if len(rounds) != len(values) or not rounds:
        raise ContractError("ours trajectory is empty or malformed")
    if rounds[0] != 0:
        common = dict(metrics.get("common_initialization", {}))
        if "initial_wb_objective" not in common:
            raise ContractError("metrics lacks the shared round-zero objective")
        rounds.insert(0, 0)
        values.insert(0, float(common["initial_wb_objective"]))
    return np.asarray(rounds, dtype=np.float64), np.asarray(values, dtype=np.float64)


def _value_at(rounds: np.ndarray, values: np.ndarray, round_number: int) -> float:
    hits = np.flatnonzero(rounds == float(round_number))
    if not hits.size:
        raise ContractError(f"trajectory does not contain required round {round_number}")
    return float(values[int(hits[0])])


def _sample_stats(values: Sequence[float]) -> dict[str, Any]:
    numbers = [float(value) for value in values]
    return {
        "samples": numbers,
        "mean": statistics.fmean(numbers),
        "sample_std": statistics.stdev(numbers) if len(numbers) > 1 else 0.0,
    }


def _paired_delta(emd: float, sinkhorn: float) -> dict[str, float]:
    if not math.isfinite(emd) or not math.isfinite(sinkhorn) or emd == 0.0:
        raise ContractError("paired delta inputs must be finite and the EMD reference nonzero")
    absolute = sinkhorn - emd
    return {"absolute": absolute, "relative": absolute / emd}


def _censored_sample_stats(
    records: Sequence[Mapping[str, Any]],
    *,
    solver: str,
    value_key: str,
    lower_bound_key: str,
) -> dict[str, Any]:
    observed = [
        float(dict(record[solver])[value_key])
        for record in records
        if dict(record[solver]).get(value_key) is not None
    ]
    lower_bounds = [
        float(dict(record[solver])[lower_bound_key])
        for record in records
        if dict(record[solver]).get(lower_bound_key) is not None
    ]
    return {
        "num_samples": len(records),
        "num_observed": len(observed),
        "num_right_censored": len(lower_bounds),
        "observed": _sample_stats(observed) if observed else None,
        "right_censor_lower_bound": _sample_stats(lower_bounds) if lower_bounds else None,
    }


def _censored_paired_delta_stats(
    records: Sequence[Mapping[str, Any]],
    *,
    metric: str,
    delta: str,
) -> dict[str, Any]:
    observed = [
        float(dict(dict(record["paired_delta"])[metric])[delta])
        for record in records
        if dict(dict(record["paired_delta"])[metric]).get("status") == "observed"
    ]
    return {
        "num_pairs": len(records),
        "num_observed_pairs": len(observed),
        "num_noncomparable_right_censored_pairs": len(records) - len(observed),
        "observed": _sample_stats(observed) if observed else None,
    }


def _seed_record(
    seed: int,
    *,
    emd_full: Mapping[str, Any],
    emd_timing: Mapping[str, Any],
    sinkhorn_full: Mapping[str, Any],
    sinkhorn_timing: Mapping[str, Any],
) -> dict[str, Any]:
    solver_metrics: dict[str, dict[str, Any]] = {}
    for label, full, timing in (
        ("emd", emd_full, emd_timing),
        ("sinkhorn", sinkhorn_full, sinkhorn_timing),
    ):
        rounds, values = _ours_trajectory(full)
        timing_rounds, timing_values = _ours_trajectory(timing)
        if timing_rounds.size > rounds.size or not np.array_equal(
            timing_rounds,
            rounds[: timing_rounds.size],
        ):
            raise ContractError(f"seed {seed} {label} timing rounds do not match the full trajectory")
        if not np.allclose(
            timing_values,
            values[: timing_values.size],
            rtol=1.0e-12,
            atol=1.0e-12,
        ):
            raise ContractError(f"seed {seed} {label} timing objectives do not match the full trajectory")
        stable = stable_round(rounds, values)
        full_run = _ours_run(full)
        timing_run = _ours_run(timing)
        timing_extra = dict(timing_run.get("extra", {}))
        completed = int(timing_extra.get("completed_rounds", -1))
        timing_seconds = float(dict(timing_run.get("runtime", {})).get("total_seconds", float("nan")))
        full_seconds = float(dict(full_run.get("runtime", {})).get("total_seconds", float("nan")))
        if completed <= 0 or not math.isfinite(timing_seconds) or not math.isfinite(full_seconds):
            raise ContractError(f"seed {seed} has invalid runtime calibration")
        final_recorded_round = int(rounds[-1])
        stable_observed = stable is not None
        stable_time_or_bound = timing_seconds / completed * (
            int(stable) if stable_observed else final_recorded_round
        )
        minimum_index = int(np.argmin(values))
        run_minimum = float(values[minimum_index])
        solver_metrics[label] = {
            "round160": _value_at(rounds, values, DISPLAY_ROUND),
            "final": float(values[-1]),
            "run_minimum": run_minimum,
            "run_minimum_round": int(rounds[minimum_index]),
            "final_vs_run_minimum_relative_increase": (
                float(values[-1]) - run_minimum
            )
            / max(abs(run_minimum), np.finfo(np.float64).eps),
            "stable_round": stable,
            "stable_round_observed": stable_observed,
            "stable_round_right_censor_lower_bound": (
                None if stable_observed else final_recorded_round
            ),
            "full_runtime_seconds": full_seconds,
            "stable_time_seconds": stable_time_or_bound if stable_observed else None,
            "stable_time_right_censor_lower_bound_seconds": (
                None if stable_observed else stable_time_or_bound
            ),
        }
    paired: dict[str, dict[str, Any]] = {
        metric: _paired_delta(
            float(solver_metrics["emd"][metric]), float(solver_metrics["sinkhorn"][metric])
        )
        for metric in (
            "round160",
            "final",
            "run_minimum",
            "full_runtime_seconds",
        )
    }
    for metric in ("stable_round", "stable_time_seconds"):
        if (
            solver_metrics["emd"][metric] is not None
            and solver_metrics["sinkhorn"][metric] is not None
        ):
            paired[metric] = {
                "status": "observed",
                **_paired_delta(
                    float(solver_metrics["emd"][metric]),
                    float(solver_metrics["sinkhorn"][metric]),
                ),
            }
        else:
            paired[metric] = {
                "status": "not_comparable_due_right_censoring",
                "absolute": None,
                "relative": None,
            }
    return {"seed": seed, "emd": solver_metrics["emd"], "sinkhorn": solver_metrics["sinkhorn"], "paired_delta": paired}


def _render_aggregate(
    path: Path,
    emd_payloads: Sequence[Mapping[str, Any]],
    sinkhorn_payloads: Sequence[Mapping[str, Any]],
    records: Sequence[Mapping[str, Any]],
) -> None:
    trajectory_ends = [
        int(_ours_trajectory(payload)[0][-1])
        for payload in (*emd_payloads, *sinkhorn_payloads)
    ]
    reference_rounds = np.arange(1, min(trajectory_ends) + 1, dtype=np.float64)
    fig, (curve_ax, bar_ax) = plt.subplots(1, 2, figsize=(9.2, 4.1), gridspec_kw={"width_ratios": [2.1, 1.0]})
    for label, color, payloads in (
        ("Exact EMD local solver", "#2455a4", emd_payloads),
        ("Sinkhorn local solver", "#b23a48", sinkhorn_payloads),
    ):
        curve_samples: list[np.ndarray] = []
        for payload in payloads:
            rounds, values = _ours_trajectory(payload)
            curve_samples.append(np.interp(reference_rounds, rounds, values))
        matrix = np.asarray(curve_samples, dtype=np.float64)
        mean = matrix.mean(axis=0)
        std = matrix.std(axis=0, ddof=1)
        curve_ax.plot(reference_rounds, mean, color=color, label=label, linewidth=1.8)
        curve_ax.fill_between(reference_rounds, mean - std, mean + std, color=color, alpha=0.22)
    curve_ax.set_xlabel("Round (shared round 0 omitted)")
    curve_ax.set_ylabel("Exact-EMD WB objective")
    curve_ax.axvline(DISPLAY_ROUND, color="#777777", linestyle=":", linewidth=1.0)
    curve_ax.grid(alpha=0.3)
    curve_ax.legend(frameon=False, fontsize=9)
    labels = ["Exact EMD", "Sinkhorn"]
    timing_samples: list[list[float]] = []
    censored_counts: list[int] = []
    for solver in ("emd", "sinkhorn"):
        solver_samples: list[float] = []
        censored = 0
        for record in records:
            metrics = dict(record[solver])
            if metrics["stable_time_seconds"] is not None:
                solver_samples.append(float(metrics["stable_time_seconds"]))
            else:
                solver_samples.append(
                    float(metrics["stable_time_right_censor_lower_bound_seconds"])
                )
                censored += 1
        timing_samples.append(solver_samples)
        censored_counts.append(censored)
    means = [statistics.fmean(values) for values in timing_samples]
    errors = [statistics.stdev(values) for values in timing_samples]
    bars = bar_ax.bar(
        labels,
        means,
        yerr=errors,
        color=["#2455a4", "#b23a48"],
        alpha=0.86,
        capsize=4,
    )
    upper_data_bound = max(
        mean + error for mean, error in zip(means, errors, strict=True)
    )
    bar_ax.set_ylim(0.0, upper_data_bound * 1.16)
    for index, count in enumerate(censored_counts):
        if count:
            bars[index].set_hatch("//")
            bar_ax.text(
                index,
                means[index] + errors[index] + upper_data_bound * 0.02,
                f"> {means[index]:.0f} s\n{count}/{len(records)} right-censored",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    bar_ax.set_ylabel("Stable time / right-censor lower bound (s)")
    bar_ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def aggregate(
    output_root: Path | str = DEFAULT_OUTPUT_ROOT,
    sinkhorn_reg: float = DEFAULT_SINKHORN_REG,
) -> dict[str, Any]:
    root = _repo_path(output_root, field="output-root")
    tau = _validated_sinkhorn_reg(sinkhorn_reg)
    jobs = build_jobs(root, tau)
    snapshot = _load_source_snapshot(root)
    validation_snapshot = _create_validation_snapshot(root)
    index = _read_json(snapshot.path_for(RESULTS_INDEX))
    by_key = {(job.phase, job.seed): job for job in jobs}
    validations = {
        job.job_id: validate_variant(
            job,
            index,
            source_metrics_path=snapshot.path_for(job.source_metrics),
        )
        for job in jobs
    }
    records: list[dict[str, Any]] = []
    emd_full_payloads: list[dict[str, Any]] = []
    sinkhorn_full_payloads: list[dict[str, Any]] = []
    for seed in SEEDS:
        emd_full = _read_json(snapshot.path_for(_source_path("full", seed)))
        emd_timing = _read_json(snapshot.path_for(_source_path("timing", seed)))
        sinkhorn_full = _read_json(by_key[("full", seed)].output_dir / METRICS_FILENAME)
        sinkhorn_timing = _read_json(by_key[("timing", seed)].output_dir / METRICS_FILENAME)
        emd_full_payloads.append(emd_full)
        sinkhorn_full_payloads.append(sinkhorn_full)
        records.append(
            _seed_record(
                seed,
                emd_full=emd_full,
                emd_timing=emd_timing,
                sinkhorn_full=sinkhorn_full,
                sinkhorn_timing=sinkhorn_timing,
            )
        )
    paired_metric_names = (
        "round160",
        "final",
        "run_minimum",
        "full_runtime_seconds",
    )
    descriptive_metric_names = (
        "run_minimum_round",
        "final_vs_run_minimum_relative_increase",
    )
    censored_metric_specs = {
        "stable_round": "stable_round_right_censor_lower_bound",
        "stable_time_seconds": "stable_time_right_censor_lower_bound_seconds",
    }
    metric_names = (
        *paired_metric_names,
        *descriptive_metric_names,
        *censored_metric_specs,
    )
    aggregate_metrics: dict[str, Any] = {}
    for metric in paired_metric_names:
        aggregate_metrics[metric] = {
            solver: _sample_stats([float(record[solver][metric]) for record in records])
            for solver in ("emd", "sinkhorn")
        }
        aggregate_metrics[metric]["paired_absolute_delta"] = _sample_stats(
            [float(record["paired_delta"][metric]["absolute"]) for record in records]
        )
        aggregate_metrics[metric]["paired_relative_delta"] = _sample_stats(
            [float(record["paired_delta"][metric]["relative"]) for record in records]
        )
    for metric in descriptive_metric_names:
        aggregate_metrics[metric] = {
            solver: _sample_stats([float(record[solver][metric]) for record in records])
            for solver in ("emd", "sinkhorn")
        }
    for metric, lower_bound_key in censored_metric_specs.items():
        aggregate_metrics[metric] = {
            solver: _censored_sample_stats(
                records,
                solver=solver,
                value_key=metric,
                lower_bound_key=lower_bound_key,
            )
            for solver in ("emd", "sinkhorn")
        }
        aggregate_metrics[metric]["paired_absolute_delta"] = _censored_paired_delta_stats(
            records,
            metric=metric,
            delta="absolute",
        )
        aggregate_metrics[metric]["paired_relative_delta"] = _censored_paired_delta_stats(
            records,
            metric=metric,
            delta="relative",
        )
    summary = {
        "schema_version": 2,
        "claim_tier": "reproduction-variant",
        "method_id": OURS_METHOD_ID,
        "seeds": list(SEEDS),
        "scientific_difference": "ours local OT solver only: emd -> sinkhorn",
        "evaluation_objective_solver": "emd",
        "sinkhorn_tau": tau,
        "sinkhorn_tau_provenance": (
            "unchanged evaluation.sinkhorn_reg from the authoritative base config"
            if tau == DEFAULT_SINKHORN_REG
            else "explicit controlled Sinkhorn regularization selected for this solver-only variant"
        ),
        "execution_pruning": "all non-ours methods are disabled; authoritative hash-indexed EMD-source artifacts are reused",
        "stable_round_definition": {
            "metric": "first round entering its own run-minimum 0.1% band",
            "relative_gap": STABLE_RELATIVE_GAP,
            "stability_requirement": "all subsequent rounds remain in the band",
            "right_censoring": (
                "if no qualifying suffix exists, stable_round is null and the final "
                "recorded round is a strict lower bound"
            ),
        },
        "stable_time_definition": (
            "timing runtime.total_seconds / completed_rounds * observed stable_round; "
            "for a right-censored run, the same rate times the final recorded round is "
            "reported only as a strict lower bound"
        ),
        "paper_exact_promotion_status": "not_eligible_missing_paper_sinkhorn_numeric_contract",
        "blocking_inputs": [
            "the paper does not disclose the main-experiment Sinkhorn regularization, iteration cap, stopping threshold, stabilization, or failure policy"
        ],
        "proxy_inputs": [
            (
                "sinkhorn_reg=0.05 is inherited unchanged from the existing Figure 3 "
                "evaluation configuration"
                if tau == DEFAULT_SINKHORN_REG
                else f"sinkhorn_reg={tau:.17g} is an explicit controlled variant value; "
                "the paper does not disclose a main-experiment Sinkhorn numeric contract"
            )
        ],
        "evidence_status": "formal_controlled_reproduction_variant_complete",
        "runtime_comparability": {
            "status": "descriptive_only_not_solver_causal",
            "reason": (
                "the EMD wall-clock values come from reused historical authoritative "
                "artifacts rather than a concurrent paired rerun, and those source metrics "
                "do not record the full five-variable runtime environment"
            ),
        },
        "source_results_index": _relative(_repo_path(RESULTS_INDEX, field="results index")),
        "source_snapshot": {
            "path": _relative(snapshot.root),
            "manifest": _relative(snapshot.root / SOURCE_SNAPSHOT_MANIFEST),
            "manifest_sha256": _sha256(snapshot.root / SOURCE_SNAPSHOT_MANIFEST),
        },
        "validation_snapshot": {
            "path": _relative(validation_snapshot.root),
            "source": _relative(validation_snapshot.source),
            "source_sha256": validation_snapshot.source_sha256,
        },
        "validated_variant_artifacts": validations,
        "solver_audit_totals": {
            "sinkhorn_calls": sum(
                int(validation["audit"]["sinkhorn_calls"])
                for validation in validations.values()
            ),
            "sinkhorn_converged": sum(
                int(validation["audit"]["sinkhorn_converged"])
                for validation in validations.values()
            ),
            "sinkhorn_not_converged": sum(
                int(validation["audit"]["sinkhorn_not_converged"])
                for validation in validations.values()
            ),
            "emd_fallbacks": sum(
                int(validation["audit"]["emd_fallbacks"])
                for validation in validations.values()
            ),
            "exact_emd_evaluation_calls": sum(
                int(
                    validation["audit"]["scopes"]["exact_emd_evaluation"][
                        "solver_requested"
                    ]["emd"]
                )
                for validation in validations.values()
            ),
        },
        "per_seed": records,
        "aggregate": aggregate_metrics,
        "artifacts": {
            "per_seed_csv": _relative(root / "sinkhorn_solver_variant_per_seed.csv"),
            "png": _relative(root / "sinkhorn_solver_variant_comparison.png"),
            "pdf": _relative(root / "sinkhorn_solver_variant_comparison.pdf"),
        },
    }
    csv_rows: list[dict[str, Any]] = []
    fields = ["seed"]
    for solver in ("emd", "sinkhorn"):
        fields.extend(f"{solver}_{metric}" for metric in metric_names)
        fields.extend(
            (
                f"{solver}_stable_round_observed",
                f"{solver}_stable_round_right_censor_lower_bound",
                f"{solver}_stable_time_right_censor_lower_bound_seconds",
            )
        )
    for metric in (*paired_metric_names, *censored_metric_specs):
        fields.extend(
            (
                f"{metric}_delta_status",
                f"{metric}_absolute_delta",
                f"{metric}_relative_delta",
            )
        )
    for record in records:
        row: dict[str, Any] = {"seed": record["seed"]}
        for solver in ("emd", "sinkhorn"):
            for metric in metric_names:
                row[f"{solver}_{metric}"] = record[solver][metric]
            row[f"{solver}_stable_round_observed"] = record[solver][
                "stable_round_observed"
            ]
            row[f"{solver}_stable_round_right_censor_lower_bound"] = record[solver][
                "stable_round_right_censor_lower_bound"
            ]
            row[f"{solver}_stable_time_right_censor_lower_bound_seconds"] = record[
                solver
            ]["stable_time_right_censor_lower_bound_seconds"]
        for metric in (*paired_metric_names, *censored_metric_specs):
            row[f"{metric}_delta_status"] = record["paired_delta"][metric].get(
                "status", "observed"
            )
            row[f"{metric}_absolute_delta"] = record["paired_delta"][metric]["absolute"]
            row[f"{metric}_relative_delta"] = record["paired_delta"][metric]["relative"]
        csv_rows.append(row)
    _atomic_csv(root / "sinkhorn_solver_variant_per_seed.csv", csv_rows, fields)
    _render_aggregate(root / "sinkhorn_solver_variant_comparison.png", emd_full_payloads, sinkhorn_full_payloads, records)
    _load_source_snapshot(root)
    _load_validation_snapshot(root)
    summary_path = root / "sinkhorn_solver_variant_summary.json"
    _atomic_json(summary_path, summary)
    aggregate_artifact_paths = (
        summary_path,
        root / "sinkhorn_solver_variant_per_seed.csv",
        root / "sinkhorn_solver_variant_comparison.png",
        root / "sinkhorn_solver_variant_comparison.pdf",
    )
    manifest_path = root / "manifest.json"
    manifest = _read_json(manifest_path)
    if manifest.get("status") != "complete":
        raise ContractError("cannot bind aggregate artifacts to a non-complete manifest")
    manifest["aggregate_artifacts"] = [
        _artifact_record(path) for path in aggregate_artifact_paths
    ]
    _load_source_snapshot(root)
    _load_validation_snapshot(root)
    _atomic_json(manifest_path, manifest)
    return summary


def _selected_jobs(all_jobs: Sequence[Job], phase: str) -> list[Job]:
    if phase == "full":
        return [job for job in all_jobs if job.phase == "full"]
    if phase == "timing":
        return [job for job in all_jobs if job.phase == "timing"]
    if phase == "both":
        return list(all_jobs)
    return []


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run and aggregate the five-seed Figure 3 Sinkhorn local-solver variant."
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--phase", choices=("full", "timing", "both", "aggregate"), default="both")
    parser.add_argument("--max-parallel", type=int, default=1)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--sinkhorn-reg", type=float, default=DEFAULT_SINKHORN_REG)
    parser.add_argument("--max-load", type=float, default=None)
    args = parser.parse_args(argv)
    if args.max_parallel <= 0:
        parser.error("--max-parallel must be positive")
    if args.max_load is not None and args.max_load <= 0:
        parser.error("--max-load must be positive")
    if not math.isfinite(args.sinkhorn_reg) or args.sinkhorn_reg <= 0:
        parser.error("--sinkhorn-reg must be finite and positive")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    root = _repo_path(args.output_root, field="output-root")
    jobs = build_jobs(root, args.sinkhorn_reg)
    selected = _selected_jobs(jobs, args.phase)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "phase": args.phase,
                    "output_root": _relative(root),
                    "thread_environment": THREAD_ENV,
                    "resource_environment": RESOURCE_ENV,
                    "sinkhorn_reg": args.sinkhorn_reg,
                    "jobs": [
                        {
                            "job_id": job.job_id,
                            "command": _command_for_manifest(job.command),
                        }
                        for job in selected
                    ],
                    "aggregate_after_runs": args.phase == "both",
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if selected:
        execute_jobs(
            selected,
            output_root=root,
            max_parallel=args.max_parallel,
            max_load=args.max_load,
        )
    if args.phase in {"both", "aggregate"}:
        aggregate(root, args.sinkhorn_reg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
