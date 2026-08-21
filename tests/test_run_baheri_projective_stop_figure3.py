from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys
from typing import Any, Callable

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "run_baheri_projective_stop_figure3.py"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "run_baheri_projective_stop_figure3",
        SCRIPT,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _payload(module, seed: int = 3407) -> dict[str, Any]:
    completed = 7
    checkpoint_count = completed + 1
    projective = [0.0, 2e-2, 8e-3, 2e-3, 5e-4, 2e-6, 8e-7, 5e-7]
    raw = [0.0, 3.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.05]
    inner_steps = [3, 2, 4, 3, 2, 4, 3]
    display_rounds = [0.0]
    for steps in inner_steps:
        display_rounds.append(display_rounds[-1] + float(steps))
    directed_per_round = module.EXPECTED_DIRECTED_MESSAGES_PER_ROUND
    cumulative_messages = [
        int(round_value * directed_per_round) for round_value in display_rounds
    ]
    cumulative_scalars = [
        value * module.EXPECTED_SUPPORT_SIZE for value in cumulative_messages
    ]
    objective_values = [0.22, 0.13, 0.14, 0.135, 0.136, 0.134, 0.1345, 0.1344]
    trace_rounds = list(range(int(display_rounds[-1]) + 1))
    trace_objectives = [objective_values[0]]
    trace_outer = [0]
    trace_inner = [0]
    trace_terminal = [True]
    for outer_round, steps in enumerate(inner_steps, start=1):
        for inner_step in range(1, steps + 1):
            if inner_step == steps:
                value = objective_values[outer_round]
            else:
                value = (
                    objective_values[outer_round]
                    + (0.01 if inner_step % 2 else -0.006)
                )
            trace_objectives.append(value)
            trace_outer.append(outer_round)
            trace_inner.append(inner_step)
            trace_terminal.append(inner_step == steps)
    method_config = {
        "enabled": True,
        "convergence_metric": module.EXPECTED_METRIC,
        "convergence_tolerance": module.EXPECTED_TOLERANCE,
        "convergence_patience": module.EXPECTED_PATIENCE,
        "min_rounds": module.EXPECTED_MIN_ROUNDS,
        "epsilon": 0.08,
        "ridge": 1e-12,
        "event_threshold": 0.0,
        "quantization_bits": None,
        "message_clip_min": -50.0,
        "message_clip_max": 50.0,
        "inner_tolerance": 1e-6,
        "inner_step_cap": 64,
        "initialization": module.EXPECTED_INITIALIZATION,
        "inner_objective_monitoring_round_limit": (
            module.EXPECTED_MONITORING_ROUND_LIMIT
        ),
    }
    trajectory = {
        "rounds": list(range(checkpoint_count)),
        "projective_log_scaling_residual": projective,
        "raw_log_scaling_max_abs_delta": raw,
        "convergence_metric": module.EXPECTED_METRIC,
        "convergence_residual_values": list(projective),
        "objective_values": objective_values,
        "consensus_residual": [0.1 / (index + 1) for index in range(checkpoint_count)],
        "weight_update_residual": [0.0] + [0.01] * completed,
        "cumulative_runtime_seconds": [float(index) for index in range(checkpoint_count)],
        "cumulative_directed_messages": cumulative_messages,
        "cumulative_communication_scalars": cumulative_scalars,
        "cumulative_communication_rounds": display_rounds,
    }
    extra = {
        "claim_tier": "controlled-baseline",
        "requested_rounds": 500,
        "completed_rounds": completed,
        "converged": True,
        "convergence_metric": module.EXPECTED_METRIC,
        "convergence_tolerance": module.EXPECTED_TOLERANCE,
        "convergence_patience": module.EXPECTED_PATIENCE,
        "min_rounds": module.EXPECTED_MIN_ROUNDS,
        "stopping_reason": f"{module.EXPECTED_METRIC}_tolerance",
        "actual_inner_steps_per_round": inner_steps,
        "inner_consensus_residual_per_round": [5e-7] * completed,
        "active_broadcasts_per_round": [module.EXPECTED_NUM_NODES] * completed,
        "projective_log_scaling_residual_per_round": projective[1:],
        "raw_log_scaling_max_abs_delta_per_round": raw[1:],
        "convergence_residual_values_per_round": projective[1:],
        "paper_constraint_alignment": {
            "common_fixed_support": True,
            "uniform_agent_weight": True,
            "entropic_epsilon": 0.08,
            "ridge": 1e-12,
            "graph_doubly_stochastic_validated": True,
            "graph_undirected_symmetric": True,
            "graph_connected": True,
            "always_gossip_delta_zero": True,
            "full_precision_packets": True,
            "paper_native_initialization": False,
            "shared_uniform_comparison_initialization": True,
            "same_free_support_feasible_set_as_ours": False,
        },
        "initialization": module.EXPECTED_INITIALIZATION,
        "initialization_audit": {
            "schema": "baheri_initialization_audit_v1",
            "requested_mode": module.EXPECTED_INITIALIZATION,
            "algorithm_round_zero_log_scaling": "all_zero_local_constant",
            "algorithm_round_zero_weights": "uniform_one_over_support_size",
            "round_zero_is_shared_uniform": True,
            "round_zero_objective_uses_actual_algorithm_state": True,
            "round_zero_requires_central_aggregation": False,
            "round_zero_directed_messages": 0,
            "initial_neighbor_cache_directed_messages": 0,
            "paper_native_initial_s_preserved": True,
            "paper_native_s_last_preserved": True,
            "paper_native_neighbor_cache_preserved": True,
            "paper_algorithm_one_initialization_exact": False,
            "round_zero_weight_min": 1.0 / module.EXPECTED_SUPPORT_SIZE,
            "round_zero_weight_max": 1.0 / module.EXPECTED_SUPPORT_SIZE,
        },
        "communication_checkpoint_semantics": "not_recorded",
        "result_weights_source": (
            "exp_normalized_arithmetic_mean_of_log_states_at_completed_outer_checkpoint"
        ),
        "offline_consensus_aggregation": (
            "paper_shared_candidate_exp_normalize_mean_log_state_after_inner_consensus"
        ),
        "outer_stopping_semantics": {
            "paper_eq14_raw_residual": "max_abs(z_new-z_old)",
            "controlled_adaptation": "hilbert_projective_log_scaling_residual",
            "controlled_residual": "max_nodes(max(delta_z)-min(delta_z))",
            "stop_timing": "immediately_after_completed_outer_iteration",
            "post_stop_updates": False,
        },
    }
    return {
        "resolved_config": {
            "seed": seed,
            "measure_setting": {
                "mode": "kroshnin_2019_truncated_gaussians",
                "num_measures": module.EXPECTED_NUM_NODES,
                "dimension": 2,
                "data_seed": seed,
                "train_sample_seed": seed + 1,
                "eval_sample_seed": seed + 2,
            },
            "fixed_support": {"grid_shape": [8, 8]},
            "graph": {
                "topology": "exponential",
                "mixing_method": "metropolis",
                "seed": seed + 20,
            },
            "budget": {
                "rounds": 500,
                "convergence": {"enabled": False},
            },
            "baselines": {
                module.METHOD_ID: method_config,
                module.DISABLED_CONTROLLED_METHOD_ID: {"enabled": False},
            },
            "evaluation": {
                "objective_solver": "emd",
                "sinkhorn_reg": 0.05,
            },
        },
        "thread_environment": dict(module.THREAD_ENV),
        "common_initialization": {
            "method": "shared_fixed_support_uniform_initialization",
            "grid_shape": [8, 8],
            "support_count": module.EXPECTED_SUPPORT_SIZE,
            "objective_solver": "emd",
            "initial_wb_objective": objective_values[0],
        },
        "runs": [
            {
                "method_id": module.METHOD_ID,
                "trajectory": trajectory,
                "extra": extra,
                "communication": {
                    "num_directed_messages_per_gossip": directed_per_round,
                    "directed_messages": cumulative_messages[-1],
                    "communication_scalars": cumulative_scalars[-1],
                    "communication_round_equivalents": display_rounds[-1],
                    "actual_inner_steps": int(display_rounds[-1]),
                    "outer_event_directed_messages": (
                        completed * directed_per_round
                    ),
                    "first_inner_step_directed_messages": (
                        completed * directed_per_round
                    ),
                    "event_only_directed_messages": 0,
                },
                "computation": {
                    "objective_eval_count": checkpoint_count,
                },
                "runtime": {},
                "final_wb_objective": trajectory["objective_values"][-1],
            }
        ],
    }


def test_synthetic_formal_payload_passes_closed_contract():
    module = _load_module()

    validation = module.validate_metrics_payload(
        _payload(module),
        expected_seed=3407,
    )

    assert validation["status"] == "passed"
    assert validation["completed_outer_rounds"] == 7
    assert validation["display_communication_rounds"] == 21
    assert validation["outer_objective_checkpoint_count"] == 8
    assert validation["initialization"] == "shared_uniform"
    assert validation["round_zero_wb_objective"] == 0.22
    assert validation["final_projective_residual"] == 5e-7
    assert validation["final_raw_log_scaling_residual"] == 0.05
    objectives = _payload(module)["runs"][0]["trajectory"]["objective_values"]
    assert any(right > left for left, right in zip(objectives, objectives[1:]))


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda payload: payload["resolved_config"]["evaluation"].update(
                {"objective_solver": "sinkhorn"}
            ),
            "shared Figure 3",
        ),
        (
            lambda payload: payload["runs"][0]["trajectory"][
                "projective_log_scaling_residual"
            ].__setitem__(-3, 5e-7),
            "first valid stop",
        ),
        (
            lambda payload: payload["runs"][0]["trajectory"][
                "cumulative_communication_rounds"
            ].__setitem__(-1, 22.0),
            "outer checkpoints",
        ),
        (
            lambda payload: payload["runs"][0]["extra"][
                "outer_stopping_semantics"
            ].update({"post_stop_updates": True}),
            "controlled-stop disclosure",
        ),
        (
            lambda payload: payload["runs"].append(
                copy.deepcopy(payload["runs"][0])
            ),
            "only Baheri",
        ),
        (
            lambda payload: payload["resolved_config"]["baselines"][
                "baheri_2025_log_gossip_sinkhorn"
            ].update({"initialization": "paper_native"}),
            "method contract",
        ),
        (
            lambda payload: payload["runs"][0]["trajectory"].update(
                {"communication_checkpoints": {}}
            ),
            "must not be recorded",
        ),
        (
            lambda payload: payload["runs"][0].update(
                {"final_wb_objective": 0.5}
            ),
            "terminal objective",
        ),
    ],
)
def test_synthetic_formal_payload_fails_closed(
    mutate: Callable[[dict[str, Any]], None],
    message: str,
):
    module = _load_module()
    payload = _payload(module)
    mutate(payload)

    with pytest.raises(module.ExperimentContractError, match=message):
        module.validate_metrics_payload(payload, expected_seed=3407)


def test_manifest_command_serialization_is_stable_and_preserves_overrides(
    tmp_path: Path,
):
    module = _load_module()
    config = tmp_path / "config with spaces.yaml"
    output = tmp_path / "output with spaces"
    command = module._job_command(
        seed=3407,
        config_path=config,
        output_dir=output,
        python="/opt/custom python/bin/python",
    )

    serialized = module._command_for_manifest(command)

    assert serialized[0] == "python"
    assert serialized[1] == "scripts/run_decentralized_baseline_comparison.py"
    assert serialized[serialized.index("--config") + 1] == str(config.resolve())
    assert serialized[serialized.index("--output-dir") + 1] == str(output.resolve())
    raw_overrides = [
        serialized[index + 1]
        for index, token in enumerate(serialized[:-1])
        if token == "--override"
    ]
    assert raw_overrides == [
        "seed=3407",
        "measure_setting.data_seed=3407",
        "measure_setting.train_sample_seed=3408",
        "measure_setting.eval_sample_seed=3409",
        "graph.seed=3427",
        "baselines.zhang_2023_a2dwb.enabled=false",
    ]


def test_manifest_command_rejects_missing_required_flag():
    module = _load_module()

    with pytest.raises(
        module.ExperimentContractError,
        match="exactly one --output-dir",
    ):
        module._command_for_manifest(
            ("python", str(module.RUNNER), "--config", str(module.CONFIG))
        )


def test_source_contract_binds_scientific_dependencies_and_runtime():
    module = _load_module()

    contract = module._source_contract()

    assert contract["schema"] == module.SOURCE_CONTRACT_SCHEMA
    assert {item["role"] for item in contract["files"]} == set(
        module.SOURCE_PATHS
    )
    runtime = contract["runtime_environment"]
    assert runtime["python_implementation"]
    assert runtime["python_version"]
    assert set(runtime["packages"]) == {"numpy", "scipy", "POT", "PyYAML"}
    canonical = {
        "schema": contract["schema"],
        "files": contract["files"],
        "runtime_environment": runtime,
    }
    assert contract["canonical_sha256"] == module._canonical_sha256(canonical)
