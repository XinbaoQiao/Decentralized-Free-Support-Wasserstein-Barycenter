from __future__ import annotations

import json

import numpy as np


from decentralized_wb.least_squares_dro import (
    LeastSquaresDROConfig,
    generate_seed_data,
    shared_wdro_initial_state,
    solve_centralized_wdro,
)
from decentralized_wb.least_squares_wbdro import (
    NodewiseProtocolConfig,
    run_decentralized_itg,
    run_seed_nodewise_protocol,
)


def quick_protocol() -> NodewiseProtocolConfig:
    dro = LeastSquaresDROConfig(
        agent_count=3,
        samples_per_agent=5,
        validation_samples=60,
        cooperative_max_iterations=3,
        wdro_max_iterations=5,
        min_iterations=2,
    )
    return NodewiseProtocolConfig(
        dro=dro,
        support_size=4,
        gossip_steps=1,
        barycenter_max_iterations=2,
        additional_edges=(),
    )


def test_itg_shapes_finiteness_and_determinism() -> None:
    config = quick_protocol()
    data = generate_seed_data(config.dro, 7)
    first = run_decentralized_itg(data, config, 7)
    second = run_decentralized_itg(data, config, 7)
    assert first.local_supports.shape == (3, 4, 5)
    assert first.mean_support.shape == (4, 5)
    assert np.all(np.isfinite(first.local_supports))
    assert np.array_equal(first.local_supports, second.local_supports)
    assert first.communication_rounds == first.iterations
    assert first.status in {"objective_converged", "objective_max_iterations"}
    assert (
        first.support_consensus_diagnostic_tolerance
        == config.support_consensus_diagnostic_tolerance
    )
    assert first.support_consensus_diagnostic_tolerance_met is (
        first.support_consensus_rmse
        <= config.support_consensus_diagnostic_tolerance
    )


def test_mean_support_compatibility_path_and_json_ready_result() -> None:
    config = quick_protocol()
    result = run_seed_nodewise_protocol(config, 11)
    data = generate_seed_data(config.dro, 11)
    direct = solve_centralized_wdro(
        result.barycenter.mean_support,
        data,
        config.dro,
        11,
        initial_state=shared_wdro_initial_state(config.dro, 11),
    )
    assert np.array_equal(result.mean_support_wdro.decision, direct.decision)
    assert result.mean_support_wdro.validation_loss == direct.validation_loss
    assert np.allclose(
        result.node_losses,
        [node.validation_loss for node in result.node_support_wdro],
    )
    assert np.isfinite(result.node_loss_dispersion_rms)
    assert result.node_loss_max_minus_min == np.ptp(result.node_losses)
    json.dumps(result.to_dict())
