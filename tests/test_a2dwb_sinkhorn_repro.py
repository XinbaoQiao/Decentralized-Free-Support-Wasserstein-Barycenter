from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "run_a2dwb_sinkhorn_repro.py"
CONFIG = PROJECT_ROOT / "configs" / "a2dwb_sinkhorn_repro.yaml"


def _load_module():
    spec = importlib.util.spec_from_file_location("run_a2dwb_sinkhorn_repro", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _strings(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, str):
        yield value


def test_figure3_profile_is_frozen_but_not_default():
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    figure3 = config["profiles"]["figure3"]
    assert figure3 == {
        "num_agents": 1024,
        "local_support_size_train": 64,
        "local_support_size_eval": 256,
        "num_atoms": 64,
        "rounds": 500,
        "gossip_steps": 3,
        "eta": 0.8,
        "topology": "exponential",
        "mixing_method": "metropolis",
        "a2dwb": {"beta": 0.2, "gamma": 0.01, "batch_size": 32},
        "sinkhorn_reg": 0.01,
        "num_workers": 32,
    }
    assert _load_module().run_experiment.__defaults__ == ("quick", 3407)


def test_quick_profile_is_deterministic_and_has_strict_purpose_scoped_audit():
    module = _load_module()
    first = module.run_experiment(profile="quick", seed=17)
    second = module.run_experiment(profile="quick", seed=17)

    assert first["claim_tier"] == "controlled-baseline"
    assert first["metric"] == "mean_squared_W2_exact_emd"
    assert set(first["software"]) == {"python", "numpy", "scipy", "pot", "pyyaml"}
    assert first["benchmark"]["data_seed"] == 17
    assert first["benchmark"]["train_sample_seed"] == 18
    assert first["benchmark"]["eval_sample_seed"] == 19
    assert first["benchmark"]["graph_seed"] == 37
    assert first["methods"]["a2dwb_controlled_baseline"]["evaluation_solver"] == "emd"
    ours = first["methods"]["ours_sinkhorn"]
    assert ours["training_solver"] == "sinkhorn"
    assert ours["sinkhorn_reg"] == 0.05
    assert ours["evaluation_solver"] == "emd"
    assert ours["allow_emd_fallback"] is False
    assert first["methods"]["a2dwb_controlled_baseline"]["objective"] == second["methods"]["a2dwb_controlled_baseline"]["objective"]
    assert ours["objective"] == second["methods"]["ours_sinkhorn"]["objective"]

    scopes = ours["solver_audit"]["scopes"]
    for name in ("update_local_ot", "round_diagnostic"):
        assert scopes[name]["effective_solver_status"] == "sinkhorn"
        assert scopes[name]["effective_solver"]["emd"] == 0
        assert scopes[name]["fallback_count"] == 0
        assert scopes[name]["nonconverged_count"] == 0
    assert scopes["exact_emd_evaluation"]["effective_solver_status"] == "emd"
    assert scopes["exact_emd_evaluation"]["effective_solver"]["sinkhorn"] == 0
    assert scopes["unspecified"]["effective_solver_status"] == "none"
    assert sum(scopes["unspecified"]["solver_requested"].values()) == 0


def test_cli_stdout_is_json_without_machine_paths_or_usernames():
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--profile", "quick", "--seed", "19"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    serialized = json.dumps(payload)
    assert payload["profile"] == "quick"
    assert str(PROJECT_ROOT) not in serialized
    assert not any(value.startswith("/") for value in _strings(payload))
