from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = PROJECT_ROOT / "scripts" / "run_wbdro_nodewise_consensus.py"


def _load_runner():
    spec = importlib.util.spec_from_file_location(
        "run_wbdro_nodewise_consensus", RUNNER_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("unable to load WDRO runner")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    lowered = str(value).strip().lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    raise ValueError(f"expected boolean value, got {value!r}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_existing_artifact_closure(output_dir: Path) -> dict[str, Any]:
    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for record in manifest["artifacts"]:
        artifact = PROJECT_ROOT / record["path"]
        if not artifact.is_file():
            raise FileNotFoundError(f"missing existing artifact: {artifact}")
        if artifact.stat().st_size != int(record["size_bytes"]):
            raise ValueError(f"existing artifact size mismatch: {artifact}")
        if _sha256(artifact) != str(record["sha256"]):
            raise ValueError(f"existing artifact hash mismatch: {artifact}")
    return manifest


def _verify_protocol_unchanged(
    current: dict[str, Any], existing: dict[str, Any]
) -> None:
    ignored = {"seeds", "output_dir", "execution"}
    current_core = {key: value for key, value in current.items() if key not in ignored}
    existing_core = {key: value for key, value in existing.items() if key not in ignored}
    current_reference = dict(current_core.pop("compatibility_reference"))
    existing_reference = dict(existing_core.pop("compatibility_reference"))
    if current_reference.get("snapshot_path") != existing_reference.get("snapshot_path"):
        raise ValueError("the compatibility reference path changed")
    if current_core != existing_core:
        raise ValueError("the 30-seed config changes more than the seed list")


def _reconstruct_existing_results(
    runner,
    output_dir: Path,
    config,
    allowed_seeds: set[int],
):
    raw_rows = _read_csv(output_dir / "raw_node_metrics.csv")
    seed_rows = _read_csv(output_dir / "seed_summary.csv")
    observed_seeds = {int(row["seed"]) for row in raw_rows}
    if not observed_seeds or not observed_seeds.issubset(allowed_seeds):
        raise ValueError("existing seed set is empty or outside the target seed set")

    results = []
    mixing = runner.ieee_augmented_ring_mixing(
        config.dro.agent_count, config.additional_edges
    )
    for seed in sorted(observed_seeds):
        cooperative_rows = sorted(
            (
                row
                for row in raw_rows
                if int(row["seed"]) == seed
                and row["method"] == runner.COOPERATIVE_METHOD
            ),
            key=lambda row: int(row["agent"]),
        )
        decentralized_rows = sorted(
            (
                row
                for row in raw_rows
                if int(row["seed"]) == seed
                and row["method"] == runner.DEC_WBDRO_METHOD
            ),
            key=lambda row: int(row["agent"]),
        )
        if len(cooperative_rows) != config.dro.agent_count or len(
            decentralized_rows
        ) != config.dro.agent_count:
            raise ValueError(f"seed {seed} is not agent-complete")
        seed_record = {
            row["method"]: row
            for row in seed_rows
            if int(row["seed"]) == seed
        }
        if set(seed_record) != set(runner.METHOD_ORDER):
            raise ValueError(f"seed {seed} is not method-complete")

        state_path = PROJECT_ROOT / cooperative_rows[0]["state_artifact"]
        expected_hash = cooperative_rows[0]["state_artifact_sha256"]
        if _sha256(state_path) != expected_hash:
            raise ValueError(f"state artifact hash mismatch for seed {seed}")
        with np.load(state_path, allow_pickle=False) as state:
            arrays = {name: state[name].copy() for name in state.files}

        validation_features = arrays["validation_features"]
        validation_targets = arrays["validation_targets"]
        cooperative_losses = np.asarray(
            [float(row["validation_loss"]) for row in cooperative_rows]
        )
        decentralized_losses = np.asarray(
            [float(row["validation_loss"]) for row in decentralized_rows]
        )
        cooperative_decisions = arrays["cooperative_decisions"]
        cooperative_lambdas = arrays["cooperative_lambdas"]
        cooperative_mean_decision = arrays[
            "cooperative_mean_decision_compatibility"
        ]
        cooperative = runner.CooperativeDROResult(
            x_values=cooperative_decisions,
            lambda_values=cooperative_lambdas,
            mean_decision=cooperative_mean_decision,
            mean_lambda=float(cooperative_lambdas.mean()),
            mean_state_loss=runner.validation_loss(
                cooperative_mean_decision,
                validation_features,
                validation_targets,
            ),
            node_losses=cooperative_losses,
            node_loss_dispersion_rms=float(
                cooperative_rows[0]["loss_dispersion_rms"]
            ),
            node_loss_max_minus_min=float(cooperative_rows[0]["loss_range"]),
            consensus_error=float(cooperative_rows[0]["state_consensus_error"]),
            objective_value=float("nan"),
            iterations=int(cooperative_rows[0]["optimization_iterations"]),
            status=cooperative_rows[0]["solver_status"],
            mixing_matrix=mixing,
        )

        local_supports = arrays["dec_wbdro_local_supports"]
        mean_support = arrays["dec_wbdro_mean_support_compatibility"]
        barycenter_iterations = int(
            decentralized_rows[0]["barycenter_iterations"]
        )
        barycenter = runner.ITGBarycenterResult(
            local_supports=local_supports,
            mean_support=mean_support,
            support_consensus_rmse=float(
                decentralized_rows[0]["state_consensus_error"]
            ),
            support_consensus_diagnostic_tolerance=(
                config.support_consensus_diagnostic_tolerance
            ),
            support_consensus_diagnostic_tolerance_met=_as_bool(
                seed_record[runner.DEC_WBDRO_METHOD][
                    "support_consensus_diagnostic_tolerance_met"
                ]
            ),
            objective_history=(),
            iterations=barycenter_iterations,
            communication_rounds=int(
                decentralized_rows[0]["communication_rounds"]
            ),
            status=seed_record[runner.DEC_WBDRO_METHOD][
                "barycenter_objective_status"
            ],
        )

        node_decisions = arrays["dec_wbdro_node_decisions"]
        node_lambdas = arrays["dec_wbdro_node_lambdas"]
        node_results = tuple(
            runner.CentralizedWDROResult(
                decision=node_decisions[index],
                lambda_value=float(node_lambdas[index]),
                validation_loss=float(decentralized_losses[index]),
                objective_value=float("nan"),
                iterations=int(decentralized_rows[index]["optimization_iterations"]),
                status=decentralized_rows[index]["solver_status"],
            )
            for index in range(config.dro.agent_count)
        )
        mean_decision = arrays[
            "dec_wbdro_mean_support_decision_compatibility"
        ]
        mean_support_result = runner.CentralizedWDROResult(
            decision=mean_decision,
            lambda_value=float("nan"),
            validation_loss=runner.validation_loss(
                mean_decision, validation_features, validation_targets
            ),
            objective_value=float("nan"),
            iterations=max(result.iterations for result in node_results),
            status="ok",
        )
        results.append(
            runner.NodewiseProtocolResult(
                seed=seed,
                cooperative=cooperative,
                barycenter=barycenter,
                mean_support_wdro=mean_support_result,
                node_support_wdro=node_results,
                node_losses=decentralized_losses,
                node_loss_dispersion_rms=float(
                    decentralized_rows[0]["loss_dispersion_rms"]
                ),
                node_loss_max_minus_min=float(
                    decentralized_rows[0]["loss_range"]
                ),
            )
        )
    return results


def _update_extension_provenance(
    runner,
    output_dir: Path,
    reused_seeds: list[int],
    new_seeds: list[int],
) -> dict[str, Any]:
    extension = {
        "policy": "prospective_contiguous_seed_extension_without_selection",
        "original_seed_count": len(reused_seeds),
        "target_seed_count": len(reused_seeds) + len(new_seeds),
        "reused_seeds": reused_seeds,
        "newly_executed_seeds": new_seeds,
        "all_non_seed_experiment_settings_unchanged": True,
        "existing_artifact_hash_closure_verified_before_extension": True,
    }
    metrics_path = output_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["seed_extension"] = extension
    runner._write_json(metrics_path, metrics)

    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["seed_extension"] = extension
    manifest["effective_invocation"] = [
        "python",
        "scripts/extend_wbdro_nodewise_consensus_seeds.py",
        "--config",
        "configs/wbdro_nodewise_consensus.yaml",
        "--max-parallel",
        str(manifest["max_parallel"]),
    ]
    script_record = runner._artifact_record(Path(__file__))
    if not any(
        record["path"] == script_record["path"]
        for record in manifest["source_files"]
    ):
        manifest["source_files"].append(script_record)
    for record in manifest["artifacts"]:
        if record["path"] == runner._project_relative(metrics_path):
            record.update(runner._artifact_record(metrics_path))
            break
    else:
        raise ValueError("metrics artifact missing from manifest")
    runner._write_json(manifest_path, manifest)
    return metrics["paired_seed_inference"]


def run(config_path: Path, max_parallel: int) -> dict[str, Any]:
    runner = _load_runner()
    raw = runner._load_yaml(config_path)
    config = runner._protocol_config(raw)
    target_seeds = [int(seed) for seed in raw["seeds"]]
    runner._validate_claim_contract(raw, config, target_seeds)
    output_dir = runner._resolve_output_dir(raw, None)
    _verify_existing_artifact_closure(output_dir)
    existing_config = yaml.safe_load(
        (output_dir / "resolved_config.yaml").read_text(encoding="utf-8")
    )
    _verify_protocol_unchanged(raw, existing_config)

    existing_results = _reconstruct_existing_results(
        runner, output_dir, config, set(target_seeds)
    )
    reused_seeds = [result.seed for result in existing_results]
    if reused_seeds != list(range(2026, 2036)):
        raise ValueError(
            "the authoritative starting output must contain seeds 2026--2035"
        )
    missing_seeds = [seed for seed in target_seeds if seed not in reused_seeds]
    if missing_seeds != list(range(2036, 2056)):
        raise ValueError("the extension must add exactly seeds 2036--2055")

    new_results = runner._run_protocols(config, missing_seeds, max_parallel)
    all_results = sorted(
        [*existing_results, *new_results], key=lambda result: result.seed
    )
    new_rows = runner._raw_node_rows(
        new_results,
        {
            result.seed: {"path": "pending", "sha256": "pending"}
            for result in new_results
        },
    )
    alignment = runner._terminal_decision_alignment_checks(
        new_results, config, new_rows
    )
    if not all(bool(check["passed"]) for check in alignment.values()):
        raise RuntimeError("new-seed terminal decision alignment failed")
    if not all(
        result.cooperative.status == "ok"
        and result.barycenter.status == "objective_converged"
        and all(solve.status == "ok" for solve in result.node_support_wdro)
        for result in new_results
    ):
        raise RuntimeError("one or more new-seed solvers did not converge")

    tmp_root = PROJECT_ROOT / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    backup_parent = Path(
        tempfile.mkdtemp(prefix="wbdro_30seed_backup_", dir=tmp_root)
    )
    backup_output = backup_parent / output_dir.name
    os.replace(output_dir, backup_output)
    try:
        summary = runner.run(
            config_path=config_path,
            output_dir_override=str(output_dir),
            max_parallel=max_parallel,
            precomputed_results=all_results,
        )
        inference = _update_extension_provenance(
            runner, output_dir, reused_seeds, missing_seeds
        )
    except BaseException:
        if output_dir.exists():
            shutil.rmtree(output_dir)
        os.replace(backup_output, output_dir)
        shutil.rmtree(backup_parent)
        raise

    shutil.rmtree(backup_parent)
    return {
        **summary,
        "reused_seeds": reused_seeds,
        "newly_executed_seeds": missing_seeds,
        "paired_seed_inference": inference,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extend the authoritative WDRO result from 10 to 30 contiguous seeds "
            "without changing any non-seed experiment setting."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/wbdro_nodewise_consensus.yaml"),
    )
    parser.add_argument("--max-parallel", type=int, default=10)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    config_path = (
        args.config if args.config.is_absolute() else PROJECT_ROOT / args.config
    ).resolve()
    summary = run(config_path, args.max_parallel)
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
