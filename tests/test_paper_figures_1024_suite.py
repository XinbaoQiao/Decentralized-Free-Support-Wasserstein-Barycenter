import importlib.util
import json
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_suite_module():
    path = PROJECT_ROOT / "scripts" / "run_paper_figures_1024.py"
    spec = importlib.util.spec_from_file_location("run_paper_figures_1024", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _override_mapping(command: tuple[str, ...]) -> dict[str, str]:
    result: dict[str, str] = {}
    for index, value in enumerate(command[:-1]):
        if value == "--override":
            key, raw = command[index + 1].split("=", maxsplit=1)
            result[key] = raw
    return result


def test_plan_pins_all_formal_configs_seed_contract_and_renderer_clis():
    module = _load_suite_module()
    configs = module._load_all_configs()
    module._validate_configs(configs)

    steps = module._build_steps(configs, set(module.FIGURES))
    assert [step.step_id for step in steps] == [
        "figure3_seed_3407",
        "figure3_seed_3419",
        "figure3_seed_3431",
        "figure3_seed_3443",
        "figure3_seed_3457",
        "figure3_timing_seed_3407",
        "figure3_timing_seed_3419",
        "figure3_timing_seed_3431",
        "figure3_timing_seed_3443",
        "figure3_timing_seed_3457",
        "figure3_render",
        "figure4_run",
        "figure4_render",
        "figure6_run",
        "figure6_render",
        "figure7_run",
    ]

    for step, seed in zip(steps[:5], module.FIGURE3_SEEDS, strict=True):
        overrides = _override_mapping(step.command)
        assert overrides == {
            "seed": str(seed),
            "measure_setting.data_seed": str(seed),
            "measure_setting.train_sample_seed": str(seed + 1),
            "measure_setting.eval_sample_seed": str(seed + 2),
            "graph.seed": str(seed + 20),
        }
        assert step.protected_dir == PROJECT_ROOT / "outputs" / "paper_agents_1024" / "figure3" / f"seed_{seed}" / "run"

    for step, seed in zip(steps[5:10], module.FIGURE3_SEEDS, strict=True):
        overrides = _override_mapping(step.command)
        assert overrides == {
            "seed": str(seed),
            "measure_setting.data_seed": str(seed),
            "measure_setting.train_sample_seed": str(seed + 1),
            "measure_setting.eval_sample_seed": str(seed + 2),
            "graph.seed": str(seed + 20),
            "budget.convergence.enabled": "true",
            "budget.convergence.metric": "objective_change",
            "budget.convergence.tolerance": "1.0e-5",
            "budget.convergence.patience": "5",
            "budget.convergence.min_rounds": "20",
            "baselines.baheri_2025_log_gossip_sinkhorn.enabled": "false",
        }
        assert step.protected_dir == (
            PROJECT_ROOT / "outputs" / "paper_agents_1024" / "figure3" / "convergence_timing" / f"seed_{seed}" / "run"
        )

    figure3_render = steps[10]
    assert figure3_render.command.count("--metrics") == 5
    assert figure3_render.command.count("--timing-metrics") == 5
    expected_index = figure3_render.command.index("--expected-num-seeds")
    assert figure3_render.command[expected_index + 1] == "5"

    figure4_run = steps[11]
    assert figure4_run.command[1:] == (
        "scripts/run_mnist_fixed_vs_free.py",
        "--config",
        "configs/mnist_fixed_vs_free_formal_1024.yaml",
    )
    figure4_render = steps[12]
    assert figure4_render.command[1] == "scripts/render_mnist_round_snapshots.py"
    assert figure4_render.command[figure4_render.command.index("--fixed-rounds") + 1] == "0,100,1000,5000"
    assert figure4_render.command[figure4_render.command.index("--free-rounds") + 1] == "0,1,3,5"

    figure6_run = steps[13]
    assert [path.name for path in figure6_run.artifacts] == [
        "sharp_features_fixed_vs_free_metrics.json",
        "resolved_config.yaml",
    ]
    figure6_render = steps[14]
    assert figure6_render.command[1] == "scripts/render_sharp_features_fixed_vs_free_from_metrics.py"
    assert "--overwrite" in figure6_render.command
    assert [path.name for path in figure6_render.artifacts] == ["render_provenance.json"]


def test_dry_run_reports_load_without_requiring_outputs_or_writing_manifest(tmp_path):
    module = _load_suite_module()
    configs = module._load_all_configs()
    module._validate_configs(configs)
    steps = module._build_steps(configs, {"figure6"})

    payload = module._dry_run_payload(
        steps=steps,
        max_load=1.0,
        allow_high_load=False,
        load_reader=lambda: 999.0,
    )

    assert payload["dry_run"] is True
    assert payload["load_guard"]["would_block_formal_launch"] is True
    assert payload["steps"][0]["step_id"] == "figure6_run"
    assert not (tmp_path / "manifest.json").exists()
    for artifact in payload["steps"][0]["artifacts"]:
        assert isinstance(artifact, str)


def test_figure6_validator_rejects_shared_templates_instead_of_independent_agents(tmp_path):
    module = _load_suite_module()
    metrics_path = tmp_path / "metrics.json"
    repeated_endpoint = [[0.0, 0.0], [1.0, 1.0]]
    metrics = {
        "resolved_config": {
            "line": {
                "num_agents": 1024,
                "endpoint_sampler": "independent_uniform",
            }
        },
        "line": {
            "metadata": {
                "num_agents": 1024,
                "parameters": {
                    "endpoints": [repeated_endpoint for _ in range(1024)],
                    "line_sampler": {
                        "endpoint_distribution": "independent_uniform",
                        "sample_distribution": "uniform_segment_parameter",
                    },
                },
            }
        },
        "claim_tier": "reproduction_variant",
        "display_rounds": {"fixed": 1000, "free": 10, "centralized": 10},
    }
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
    step = module.Step(
        step_id="figure6_run",
        figure="figure6",
        command=("python", "fake.py"),
        artifacts=(),
        validator=lambda step: None,
    )

    with pytest.raises(module.ArtifactValidationError, match="independently sampled"):
        module._validate_figure6(
            step,
            metrics_path=metrics_path,
            resolved_path=tmp_path / "resolved.yaml",
        )


def test_execute_steps_records_hashes_and_resumes_without_rerun(tmp_path):
    module = _load_suite_module()
    configs = module._load_all_configs()
    artifact = tmp_path / "result.json"
    manifest_path = tmp_path / "manifest.json"
    calls: list[tuple[tuple[str, ...], dict[str, str]]] = []

    def validator(step):
        payload = json.loads(artifact.read_text(encoding="utf-8"))
        if payload != {"complete": True}:
            raise module.ArtifactValidationError("not complete")

    step = module.Step(
        step_id="unit_step",
        figure="figure3",
        command=("python", "fake.py"),
        artifacts=(artifact,),
        validator=validator,
        protected_dir=tmp_path / "owned",
        description="unit step",
    )

    def runner(command, cwd, env, log_path):
        calls.append((tuple(command), dict(env)))
        artifact.write_text(json.dumps({"complete": True}), encoding="utf-8")
        return 0

    first = module.execute_steps(
        steps=[step],
        configs=configs,
        manifest_path=manifest_path,
        max_load=256.0,
        allow_high_load=False,
        command_runner=runner,
        load_reader=lambda: 1.0,
    )
    assert len(calls) == 1
    assert {key: calls[0][1][key] for key in module.THREAD_ENV} == module.THREAD_ENV
    entry = first["steps"]["unit_step"]
    assert entry["status"] == "completed"
    assert entry["last_action"] == "executed"
    assert entry["contract_sha256"] == module._step_contract_sha256(step)
    assert entry["artifacts"][0]["sha256"] == module._sha256(artifact)
    assert not list(tmp_path.glob(".manifest.json.*.tmp"))

    second = module.execute_steps(
        steps=[step],
        configs=configs,
        manifest_path=manifest_path,
        max_load=256.0,
        allow_high_load=False,
        command_runner=lambda *args: pytest.fail("validated artifact must be resumed, not rerun"),
        load_reader=lambda: 999.0,
    )
    assert second["steps"]["unit_step"]["last_action"] == "resumed"


def test_schema_v1_changed_step_contract_adopts_only_after_semantic_validation(tmp_path):
    module = _load_suite_module()
    configs = module._load_all_configs()
    artifact = tmp_path / "result.json"
    artifact.write_text('{"complete": true}', encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    manifest = module._new_manifest(configs)
    manifest["schema_version"] = module.LEGACY_MANIFEST_SCHEMA_VERSION
    manifest["steps"]["unit_step"] = {
        "status": "completed",
        "command": ["python", "old_renderer.py"],
        "description": "old contract",
        "artifacts": [
            {
                "path": module._display_path(artifact),
                "size_bytes": 1,
                "sha256": "stale-old-contract-hash",
            }
        ],
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    step = module.Step(
        step_id="unit_step",
        figure="figure3",
        command=("python", "new_renderer.py"),
        artifacts=(artifact,),
        validator=lambda step: (
            None
            if json.loads(artifact.read_text(encoding="utf-8")) == {"complete": True}
            else (_ for _ in ()).throw(module.ArtifactValidationError("not complete"))
        ),
        description="new exact convergence-time contract",
    )
    migrated = module.execute_steps(
        steps=[step],
        configs=configs,
        manifest_path=manifest_path,
        max_load=256.0,
        allow_high_load=False,
        command_runner=lambda *args: pytest.fail("valid revised artifact must be adopted, not rerun"),
        load_reader=lambda: 999.0,
    )

    assert migrated["schema_version"] == module.MANIFEST_SCHEMA_VERSION
    assert migrated["schema_migrations"][-1]["from"] == module.LEGACY_MANIFEST_SCHEMA_VERSION
    assert migrated["steps"]["unit_step"]["last_action"] == "adopted_contract_revision"
    assert migrated["steps"]["unit_step"]["contract_sha256"] == module._step_contract_sha256(step)
    migration = migrated["step_contract_migrations"][-1]
    assert migration["step_id"] == "unit_step"
    assert migration["previous_description"] == "old contract"
    assert migration["previous_artifacts"][0]["sha256"] == "stale-old-contract-hash"


def test_load_gate_and_partial_outputs_stop_before_child_launch(tmp_path):
    module = _load_suite_module()
    configs = module._load_all_configs()
    manifest_path = tmp_path / "manifest.json"
    first_artifact = tmp_path / "first.json"
    second_artifact = tmp_path / "second.json"
    step = module.Step(
        step_id="guarded_step",
        figure="figure7",
        command=("python", "fake.py"),
        artifacts=(first_artifact, second_artifact),
        validator=lambda step: None,
    )

    with pytest.raises(module.LoadGuardError, match="no formal child was launched"):
        module.execute_steps(
            steps=[step],
            configs=configs,
            manifest_path=manifest_path,
            max_load=256.0,
            allow_high_load=False,
            command_runner=lambda *args: pytest.fail("load gate must run first"),
            load_reader=lambda: 300.0,
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["steps"]["guarded_step"]["status"] == "blocked"

    first_artifact.write_text("{}", encoding="utf-8")
    with pytest.raises(module.ExistingArtifactError, match="refusing to overwrite"):
        module.execute_steps(
            steps=[step],
            configs=configs,
            manifest_path=manifest_path,
            max_load=256.0,
            allow_high_load=True,
            command_runner=lambda *args: pytest.fail("partial artifacts must stop before launch"),
            load_reader=lambda: 300.0,
        )


def test_resume_rejects_valid_but_hash_drifted_artifact(tmp_path):
    module = _load_suite_module()
    configs = module._load_all_configs()
    artifact = tmp_path / "result.json"
    manifest_path = tmp_path / "manifest.json"
    step = module.Step(
        step_id="hash_step",
        figure="figure6",
        command=("python", "fake.py"),
        artifacts=(artifact,),
        validator=lambda step: json.loads(artifact.read_text(encoding="utf-8")),
    )

    module.execute_steps(
        steps=[step],
        configs=configs,
        manifest_path=manifest_path,
        max_load=256.0,
        allow_high_load=False,
        command_runner=lambda command, cwd, env, log: (artifact.write_text('{"value": 1}', encoding="utf-8") and 0),
        load_reader=lambda: 1.0,
    )
    artifact.write_text('{"value": 2}', encoding="utf-8")

    with pytest.raises(module.ExistingArtifactError, match="changed since validation"):
        module.execute_steps(
            steps=[step],
            configs=configs,
            manifest_path=manifest_path,
            max_load=256.0,
            allow_high_load=False,
            command_runner=lambda *args: pytest.fail("hash drift must stop before launch"),
            load_reader=lambda: 1.0,
        )
