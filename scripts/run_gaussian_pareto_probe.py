from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASELINE_RUNNER = PROJECT_ROOT / "scripts" / "run_decentralized_baseline_comparison.py"


def _write_manifest(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run measured ten-round Gaussian Pareto probes.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    args = parser.parse_args()

    config_path = args.config if args.config.is_absolute() else PROJECT_ROOT / args.config
    output_root = args.output_root if args.output_root.is_absolute() else PROJECT_ROOT / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "manifest.json"
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "experiment": "gaussian_measured_pareto_probe",
        "claim_tier": "reproduction_variant",
        "config": str(config_path.relative_to(PROJECT_ROOT)),
        "seeds": [int(seed) for seed in args.seeds],
        "rounds": 10,
        "status": "running",
        "completed_runs": [],
        "failed_runs": [],
        "measurement": {
            "wall_clock": "actual total_seconds reported by each ten-round runner invocation",
            "communication": "actual protocol-counted transmitted bytes",
            "ot_entries": "actual protocol-counted processed OT cost-matrix entries",
        },
    }
    _write_manifest(manifest_path, manifest)

    for seed in args.seeds:
        run_dir = output_root / f"seed_{int(seed)}"
        metrics_path = run_dir / "baseline_comparison_metrics.json"
        try:
            if not metrics_path.exists():
                command = [
                    sys.executable,
                    str(BASELINE_RUNNER),
                    "--config",
                    str(config_path),
                    "--output-dir",
                    str(run_dir),
                    "--override",
                    f"seed={int(seed)}",
                ]
                subprocess.run(command, cwd=PROJECT_ROOT, check=True)
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
            manifest["completed_runs"].append(
                {
                    "seed": int(seed),
                    "status": "completed",
                    "metrics": str(metrics_path.relative_to(PROJECT_ROOT)),
                    "methods": [str(item["method_id"]) for item in payload.get("runs", [])],
                }
            )
        except Exception as exc:  # pragma: no cover - exercised by failed external jobs
            manifest["failed_runs"].append(
                {"seed": int(seed), "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            )
            manifest["status"] = "failed"
            _write_manifest(manifest_path, manifest)
            raise
        _write_manifest(manifest_path, manifest)

    manifest["status"] = "completed"
    _write_manifest(manifest_path, manifest)
    print(json.dumps({"manifest": str(manifest_path), "completed": len(manifest["completed_runs"])}, indent=2))


if __name__ == "__main__":
    main()
