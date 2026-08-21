from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "sha256": _sha256(path),
        "size_bytes": path.stat().st_size,
    }


def attach_five_seed_provenance(
    curve_paths: list[Path],
    timing_paths: list[Path],
) -> None:
    if len(curve_paths) != 5 or len(timing_paths) != 5:
        raise ValueError("fixture requires five curve and timing files")
    curve_paths[0].parent.mkdir(parents=True, exist_ok=True)
    seeds = [
        int(json.loads(path.read_text(encoding="utf-8"))["resolved_config"]["seed"])
        for path in curve_paths
    ]
    qualification = curve_paths[0].parent / "qualification.json"
    qualification.write_text('{"qualified":true}', encoding="utf-8")
    base_paths: dict[int, Path] = {}
    added_paths: dict[int, Path] = {}
    for seed in seeds:
        base_path = curve_paths[0].parent / f"base_{seed}.json"
        added_path = curve_paths[0].parent / f"added_{seed}.json"
        base_path.write_text(json.dumps({"seed": seed, "kind": "base"}), encoding="utf-8")
        added_path.write_text(json.dumps({"seed": seed, "kind": "added"}), encoding="utf-8")
        base_paths[seed] = base_path
        added_paths[seed] = added_path

    base_artifacts = []
    timing_artifacts = []
    for seed, timing_path in zip(seeds, timing_paths):
        base_artifacts.append(
            {
                "authoritative": True,
                "role": f"objective_trajectory_seed_{seed}",
                **_record(base_paths[seed]),
            }
        )
        timing_artifacts.append(
            {
                "authoritative": True,
                "role": f"convergence_timing_seed_{seed}",
                **_record(timing_path),
            }
        )
    authority = curve_paths[0].parent / "RESULTS_INDEX.json"
    authority.write_text(
        json.dumps(
            {
                "figures": {
                    "figure3": {
                        "overall_status": "complete",
                        "components": {
                            "objective_trajectories": {
                                "status": "complete",
                                "completed_seeds": seeds,
                                "artifacts": base_artifacts,
                            },
                            "convergence_timing": {
                                "status": "complete",
                                "completed_seeds": seeds,
                                "artifacts": timing_artifacts,
                            },
                        },
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    qualification_hash = _sha256(qualification)
    manifest = curve_paths[0].parent / "formal_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "dry_run": False,
                "qualification": {
                    "artifact": str(qualification),
                    "artifact_sha256": qualification_hash,
                },
                "jobs": [
                    {
                        "seed": seed,
                        "metrics_path": str(added_paths[seed]),
                        "metrics_sha256": _sha256(added_paths[seed]),
                        "validation": {
                            "status": "passed",
                            "qualification_sha256": qualification_hash,
                        },
                    }
                    for seed in seeds
                ],
            }
        ),
        encoding="utf-8",
    )
    authority_record = _record(authority)
    manifest_record = _record(manifest)
    qualification_record = {
        "artifact": str(qualification),
        "sha256": qualification_hash,
    }
    for seed, curve_path in zip(seeds, curve_paths):
        payload = json.loads(curve_path.read_text(encoding="utf-8"))
        payload["provenance_root"] = {
            "seed": seed,
            "authority_index": authority_record,
            "formal_manifest": manifest_record,
            "qualification": qualification_record,
            "base_metrics": _record(base_paths[seed]),
            "added_metrics": _record(added_paths[seed]),
        }
        curve_path.write_text(json.dumps(payload), encoding="utf-8")
