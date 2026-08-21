from __future__ import annotations

import copy
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "run_wbdro_nodewise_consensus.py"
FORMAL_CONFIG = PROJECT_ROOT / "configs" / "wbdro_nodewise_consensus.yaml"
QUICK_CONFIG = (
    PROJECT_ROOT / "configs" / "wbdro_nodewise_consensus_quick.yaml"
)


@pytest.fixture
def project_tmp_path(tmp_path):
    root = PROJECT_ROOT / "tmp" / "wbdro_nodewise_test_outputs" / tmp_path.name
    root.mkdir(parents=True, exist_ok=False)
    try:
        yield root
    finally:
        shutil.rmtree(root)


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "run_wbdro_nodewise_consensus",
        SCRIPT_PATH,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_formal_claim_contract_accepts_only_the_frozen_protocol() -> None:
    module = _load_script()
    raw = yaml.safe_load(FORMAL_CONFIG.read_text(encoding="utf-8"))
    config = module._protocol_config(raw)
    seeds = [int(seed) for seed in raw["seeds"]]
    module._validate_claim_contract(raw, config, seeds)
    reference, _ = module._load_compatibility_reference(raw)
    assert reference["reference_kind"] == "clean_room_adapter_stability_snapshot"
    assert reference["original_upstream_per_seed_artifact"] is None
    assert reference["paper_exact_claim_allowed"] is False
    assert reference["_verified_generator_source_bindings"]

    drifted = copy.deepcopy(raw)
    drifted["decentralized_barycenter"]["gossip_steps"] = 4
    with pytest.raises(ValueError, match="gossip_steps"):
        module._validate_claim_contract(
            drifted,
            module._protocol_config(drifted),
            seeds,
        )

    missing_reference = copy.deepcopy(raw)
    missing_reference["compatibility_reference"] = None
    with pytest.raises(ValueError, match="frozen compatibility reference"):
        module._validate_claim_contract(
            missing_reference,
            module._protocol_config(missing_reference),
            seeds,
        )

    drifted_scope = copy.deepcopy(raw)
    drifted_scope["evaluation_scope"] = "paper_exact_main_result"
    with pytest.raises(ValueError, match="evaluation_scope"):
        module._validate_claim_contract(
            drifted_scope,
            module._protocol_config(drifted_scope),
            seeds,
        )

    drifted_basename = copy.deepcopy(raw)
    drifted_basename["figure_basename"] = "renamed_figure"
    with pytest.raises(ValueError, match="figure_basename"):
        module._validate_claim_contract(
            drifted_basename,
            module._protocol_config(drifted_basename),
            seeds,
        )

    tampered_pointer = copy.deepcopy(raw)
    tampered_pointer["compatibility_reference"]["snapshot_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="snapshot SHA256 mismatch"):
        module._load_compatibility_reference(tampered_pointer)


@pytest.mark.parametrize(
    "basename",
    ["", ".", "..", "../../outside", "nested/outside", r"nested\\outside", "/tmp/outside"],
)
def test_figure_basename_must_be_a_safe_single_file_stem(
    basename: str,
) -> None:
    module = _load_script()
    with pytest.raises(ValueError, match="safe single file stem"):
        module._safe_figure_basename(basename)


def test_nonempty_output_directory_is_rejected_before_execution(
    project_tmp_path,
) -> None:
    module = _load_script()
    output_dir = project_tmp_path / "existing"
    output_dir.mkdir()
    (output_dir / "stale_manifest.json").write_text("{}\n", encoding="utf-8")

    with pytest.raises(FileExistsError, match="stale formal artifacts"):
        module.run(
            config_path=QUICK_CONFIG,
            output_dir_override=str(output_dir),
            max_parallel=1,
        )


def test_quick_cli_writes_nodewise_evidence_and_hash_valid_manifest(
    project_tmp_path,
) -> None:
    output_dir = project_tmp_path / "nodewise"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--config",
            str(QUICK_CONFIG),
            "--output-dir",
            str(output_dir),
            "--max-parallel",
            "1",
        ],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    assert summary["status"] == "complete"

    metrics = json.loads(
        (output_dir / "metrics.json").read_text(encoding="utf-8")
    )
    assert metrics["node_metric_count"] == 16
    assert metrics["post_hoc_average_used_for_node_losses"] is False
    assert metrics["compatibility"]["status"] == "not_applicable_smoke"
    assert metrics["compatibility"]["passed"] is True
    assert metrics["reproduction_gate"] == {
        "blocking_inputs": [
            (
                "The original experiment does not report terminal node states "
                "or node-local validation losses, so no paper scalar "
                "exists for a direct nodewise reproduction delta."
            )
        ],
        "compatibility_evidence_path": (
            f"{output_dir.relative_to(PROJECT_ROOT).as_posix()}/"
            "compatibility_report.json"
        ),
        "delta": None,
        "evidence_path": (
            f"{output_dir.relative_to(PROJECT_ROOT).as_posix()}/"
            "raw_node_metrics.csv"
        ),
        "metric_name": "node_local_validation_loss",
        "paper_exact_promotion_status": "not_eligible",
        "paper_value": None,
        "proxy_inputs": [],
        "reproduction_value": {
            "cooperative_dro": pytest.approx(
                metrics["method_summary"]["cooperative_dro"][
                    "mean_validation_loss"
                ]
            ),
            "dec_wbdro": pytest.approx(
                metrics["method_summary"]["dec_wbdro"]["mean_validation_loss"]
            ),
        },
        "status": "proxy_diagnostic_validated",
    }

    with (output_dir / "raw_node_metrics.csv").open(
        "r",
        encoding="utf-8",
        newline="",
    ) as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 16
    assert {row["post_hoc_average_used"] for row in rows} == {"False"}
    assert {(row["method"], row["agent"]) for row in rows} == {
        (method, str(agent))
        for method in ("cooperative_dro", "dec_wbdro")
        for agent in range(1, 5)
    }
    seed = 17
    state_path = PROJECT_ROOT / next(
        row["state_artifact"] for row in rows if int(row["seed"]) == seed
    )
    with np.load(state_path, allow_pickle=False) as state:
        assert {
            "cooperative_decisions",
            "cooperative_lambdas",
            "dec_wbdro_local_supports",
            "dec_wbdro_node_decisions",
            "dec_wbdro_node_lambdas",
            "validation_features",
            "validation_targets",
        } <= set(state.files)
        design = np.column_stack(
            (
                state["validation_features"],
                np.ones(state["validation_features"].shape[0]),
            )
        )
        targets = state["validation_targets"]
        for method, decisions_key in (
            ("cooperative_dro", "cooperative_decisions"),
            ("dec_wbdro", "dec_wbdro_node_decisions"),
        ):
            direct = np.mean(
                (design @ state[decisions_key].T - targets[:, None]) ** 2,
                axis=0,
            )
            recorded = np.asarray(
                [
                    float(row["validation_loss"])
                    for row in rows
                    if int(row["seed"]) == seed and row["method"] == method
                ]
            )
            np.testing.assert_allclose(recorded, direct, rtol=0.0, atol=1.0e-12)

    manifest = json.loads(
        (output_dir / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["status"] == "complete"
    assert manifest["compatibility_gate_passed"] is True
    assert manifest["paper_exact_promotion_status"] == "not_eligible"
    assert manifest["max_parallel"] == 1
    assert manifest["execution_environment"]["parallel_backend"] == (
        "concurrent.futures.ProcessPoolExecutor"
    )
    assert set(manifest["execution_environment"]["thread_environment"]) == {
        "CUDA_VISIBLE_DEVICES",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    }
    assert manifest["execution_environment"]["numpy_blas"]["name"]
    assert metrics["support_consensus_diagnostic"][
        "participates_in_stopping"
    ] is False
    assert metrics["support_consensus_diagnostic"][
        "participates_in_promotion_gate"
    ] is False
    for record in manifest["artifacts"]:
        artifact = PROJECT_ROOT / record["path"]
        assert artifact.is_file()
        assert artifact.stat().st_size == record["size_bytes"]
        assert hashlib.sha256(artifact.read_bytes()).hexdigest() == record["sha256"]


def test_quick_serial_and_parallel_runs_are_numerically_identical(
    project_tmp_path,
) -> None:
    serial_dir = project_tmp_path / "serial"
    parallel_dir = project_tmp_path / "parallel"
    for output_dir, workers in ((serial_dir, 1), (parallel_dir, 2)):
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                "--config",
                str(QUICK_CONFIG),
                "--output-dir",
                str(output_dir),
                "--max-parallel",
                str(workers),
            ],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr

    def _path_independent_rows(path: Path) -> list[dict[str, str]]:
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        return [
            {
                key: value
                for key, value in row.items()
                if key not in {"state_artifact", "state_artifact_sha256"}
            }
            for row in rows
        ]

    assert _path_independent_rows(
        serial_dir / "raw_node_metrics.csv"
    ) == _path_independent_rows(parallel_dir / "raw_node_metrics.csv")

    serial_metrics = json.loads(
        (serial_dir / "metrics.json").read_text(encoding="utf-8")
    )
    parallel_metrics = json.loads(
        (parallel_dir / "metrics.json").read_text(encoding="utf-8")
    )
    for key in (
        "method_summary",
        "node_summary",
        "seed_summary",
        "support_consensus_diagnostic",
        "compatibility",
    ):
        assert serial_metrics[key] == parallel_metrics[key]

    for seed in (17, 29):
        serial_state = serial_dir / "node_states" / f"seed_{seed}.npz"
        parallel_state = parallel_dir / "node_states" / f"seed_{seed}.npz"
        with (
            np.load(serial_state, allow_pickle=False) as serial_arrays,
            np.load(parallel_state, allow_pickle=False) as parallel_arrays,
        ):
            assert set(serial_arrays.files) == set(parallel_arrays.files)
            for name in serial_arrays.files:
                assert np.array_equal(
                    serial_arrays[name],
                    parallel_arrays[name],
                ), name


def test_failed_compatibility_gate_writes_no_complete_manifest_or_figure(
    project_tmp_path,
    monkeypatch,
) -> None:
    module = _load_script()
    output_dir = project_tmp_path / "forced_failure"

    def _forced_failure(*_args, **_kwargs):
        return {
            "status": "failed",
            "passed": False,
            "provenance_limitations": ["forced test failure"],
        }

    monkeypatch.setattr(module, "_compatibility_report", _forced_failure)
    with pytest.raises(RuntimeError, match="compatibility gate failed"):
        module.run(
            config_path=QUICK_CONFIG,
            output_dir_override=str(output_dir),
            max_parallel=1,
        )

    assert not (output_dir / "manifest.json").exists()
    assert not (output_dir / "wbdro_nodewise_consensus.pdf").exists()
    assert not (output_dir / "wbdro_nodewise_consensus.png").exists()
    assert (output_dir / "compatibility_report.json").is_file()
    assert (output_dir / "metrics.json").is_file()
