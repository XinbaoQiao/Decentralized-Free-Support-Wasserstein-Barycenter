from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from decentralized_wb.distributions import DiscreteMeasure
from decentralized_wb.oracle_diagnostics import (
    apply_final_consensus,
    final_consensus_communication,
    normalize_node_weights,
    objective_distribution,
    single_node_global_objective,
    support_disagreement_diagnostics,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_ROOT = PROJECT_ROOT / "scripts"
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from run_oracle_objective_revision import _evaluate_state  # noqa: E402


def test_nodewise_objective_and_distribution_are_exact_on_point_masses() -> None:
    measures = [
        DiscreteMeasure(np.array([[0.0, 0.0]]), np.array([1.0])),
        DiscreteMeasure(np.array([[2.0, 0.0]]), np.array([1.0])),
    ]
    objective = single_node_global_objective(
        np.array([[1.0, 0.0]]),
        np.array([1.0]),
        measures,
        solver="emd",
        num_workers=2,
    )
    assert objective == 1.0
    summary = objective_distribution(np.array([1.0, 2.0, 4.0]))
    assert summary["mean"] == 7.0 / 3.0
    assert summary["median"] == 2.0
    assert summary["max"] == 4.0
    assert summary["worst_node_index"] == 2


def test_disagreement_uses_reviewer_normalization() -> None:
    supports = np.array(
        [
            [[0.0, 0.0], [0.0, 0.0]],
            [[2.0, 0.0], [2.0, 0.0]],
        ]
    )
    per_node, summary = support_disagreement_diagnostics(supports)
    np.testing.assert_allclose(per_node, np.ones(2))
    assert summary["normalized_consensus_error_rms"] == 1.0
    assert summary["raw_consensus_error_rms"] == np.sqrt(2.0)


def test_final_consensus_preserves_mean_and_counts_only_off_diagonal_messages() -> None:
    supports = np.array(
        [
            [[0.0, 0.0]],
            [[2.0, 0.0]],
        ]
    )
    mixing = np.array([[0.5, 0.5], [0.5, 0.5]])
    mixed = apply_final_consensus(supports, mixing, steps=1)
    np.testing.assert_allclose(mixed, np.array([[[1.0, 0.0]], [[1.0, 0.0]]]))
    communication = final_consensus_communication(mixing, steps=3, payload_dim=2)
    assert communication == {
        "steps": 3,
        "directed_messages_per_step": 2,
        "directed_messages": 6,
        "payload_dim": 2,
        "communication_scalars": 12,
        "communication_bytes": 96,
        "bytes_per_scalar": 8,
    }


def test_shared_weights_expand_to_one_normalized_vector_per_node() -> None:
    expanded = normalize_node_weights(np.array([2.0, 2.0]), num_nodes=3, num_atoms=2)
    np.testing.assert_allclose(expanded, np.full((3, 2), 0.5))


def test_resumable_process_nodewise_evaluator_writes_complete_state(tmp_path: Path) -> None:
    measures = [
        DiscreteMeasure(np.array([[0.0, 0.0]]), np.array([1.0])),
        DiscreteMeasure(np.array([[2.0, 0.0]]), np.array([1.0])),
    ]
    supports = np.array([[[0.0, 0.0]], [[2.0, 0.0]]])
    measure_supports_path = tmp_path / "measure_supports.npy"
    measure_weights_path = tmp_path / "measure_weights.npy"
    np.save(measure_supports_path, np.stack([measure.support for measure in measures]))
    np.save(measure_weights_path, np.stack([measure.weights for measure in measures]))
    summary = _evaluate_state(
        state_dir=tmp_path / "state",
        dataset="toy",
        state_name="toy:original",
        supports=supports,
        weights=np.array([1.0]),
        eval_measures=measures,
        eval_measure_array_paths=(measure_supports_path, measure_weights_path),
        communication={
            "checkpoint_round": 1,
            "algorithm_communication_bytes": 0,
            "final_consensus_steps": 0,
            "final_consensus_communication_bytes": 0,
            "total_deployment_communication_bytes": 0,
        },
        metadata={},
        num_workers=2,
        progress_every=1,
        reference_objective=1.0,
        reference_tolerance=1e-12,
    )
    objectives = np.load(tmp_path / "state" / "nodewise_global_objectives.npy")
    np.testing.assert_allclose(objectives, np.array([2.0, 2.0]))
    assert summary["nodewise_global_objective"]["median"] == 2.0
    assert summary["runtime"]["nodewise_parallelism"] == "process_by_node"
