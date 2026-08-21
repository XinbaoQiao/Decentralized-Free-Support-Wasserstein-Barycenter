import math

import numpy as np
import pytest

import decentralized_wb.interpolate as interpolate_module
import decentralized_wb.metrics as metrics_module
from decentralized_wb.continuous import ContinuousMeasure, Exponential1D, Gaussian1D, Uniform1D
from decentralized_wb.interpolate import interpolate_support
from decentralized_wb.runner import InterpolateThenGossipRunner


def test_uniform1d_unequal_weights_use_exact_interval_means():
    support = np.array([[0.0], [10.0], [20.0]], dtype=np.float64)
    weights = np.array([0.25, 0.25, 0.50], dtype=np.float64)

    result = interpolate_support(support, Uniform1D(0.0, 8.0), weights, eta=1.0)

    assert result.ot_plan is None
    assert np.allclose(result.projected_support[:, 0], np.array([1.0, 3.0, 6.0]), atol=1e-12)
    assert np.allclose(result.interpolated_support, result.projected_support, atol=1e-12)


def test_continuous_projection_restores_unsorted_support_order():
    support = np.array([[10.0], [0.0], [20.0]], dtype=np.float64)
    weights = np.array([0.25, 0.25, 0.50], dtype=np.float64)

    result = interpolate_support(support, Uniform1D(0.0, 8.0), weights, eta=1.0)

    assert np.allclose(result.projected_support[:, 0], np.array([3.0, 1.0, 6.0]), atol=1e-12)


def test_continuous_projection_rejects_repeated_support_locations():
    support = np.array([[0.0], [0.0], [2.0]], dtype=np.float64)
    weights = np.array([0.25, 0.25, 0.50], dtype=np.float64)

    with pytest.raises(ValueError, match="repeated 1D support locations"):
        interpolate_support(support, Uniform1D(0.0, 4.0), weights, eta=1.0)


def test_standard_gaussian_median_split_uses_truncated_normal_means():
    support = np.array([[-1.0], [1.0]], dtype=np.float64)
    weights = np.array([0.5, 0.5], dtype=np.float64)

    result = interpolate_support(support, Gaussian1D(), weights, eta=1.0)

    expected = math.sqrt(2.0 / math.pi)
    assert np.allclose(result.projected_support[:, 0], np.array([-expected, expected]), atol=1e-12)


def test_general_gaussian_median_split_scales_truncated_normal_means():
    support = np.array([[-1.0], [1.0]], dtype=np.float64)
    weights = np.array([0.5, 0.5], dtype=np.float64)
    mu = 2.0
    sigma = 3.0

    result = interpolate_support(support, Gaussian1D(mean=mu, std=sigma), weights, eta=1.0)

    offset = sigma * math.sqrt(2.0 / math.pi)
    assert np.allclose(result.projected_support[:, 0], np.array([mu - offset, mu + offset]), atol=1e-12)


def test_gaussian_endpoint_intervals_have_finite_moments():
    distribution = Gaussian1D()

    left = distribution.interval_moments(0.0, 0.25)
    middle = distribution.interval_moments(0.25, 0.75)
    right = distribution.interval_moments(0.75, 1.0)

    values = [
        left.mass,
        left.first_moment,
        left.second_moment,
        left.conditional_mean,
        middle.mass,
        middle.first_moment,
        middle.second_moment,
        middle.conditional_mean,
        right.mass,
        right.first_moment,
        right.second_moment,
        right.conditional_mean,
    ]
    assert np.all(np.isfinite(values))


def test_exponential1d_median_split_uses_exact_interval_means():
    support = np.array([[0.0], [2.0]], dtype=np.float64)
    weights = np.array([0.5, 0.5], dtype=np.float64)

    result = interpolate_support(support, Exponential1D(rate=1.0), weights, eta=1.0)

    expected = np.array([1.0 - math.log(2.0), 1.0 + math.log(2.0)], dtype=np.float64)
    assert np.allclose(result.projected_support[:, 0], expected, atol=1e-12)


def test_exponential_endpoint_intervals_have_finite_moments():
    distribution = Exponential1D(loc=-2.0, rate=3.0)

    left = distribution.interval_moments(0.0, 0.25)
    right = distribution.interval_moments(0.75, 1.0)

    values = [
        left.mass,
        left.first_moment,
        left.second_moment,
        left.conditional_mean,
        right.mass,
        right.first_moment,
        right.second_moment,
        right.conditional_mean,
    ]
    assert np.all(np.isfinite(values))


def test_continuous_interpolation_respects_eta_endpoints():
    support = np.array([[0.0], [10.0]], dtype=np.float64)
    weights = np.array([0.5, 0.5], dtype=np.float64)
    measure = Uniform1D(0.0, 4.0)

    unchanged = interpolate_support(support, measure, weights, eta=0.0)
    projected = interpolate_support(support, measure, weights, eta=1.0)

    assert np.allclose(unchanged.interpolated_support, support, atol=1e-12)
    assert np.allclose(projected.interpolated_support[:, 0], np.array([1.0, 3.0]), atol=1e-12)


class TwoDimensionalContinuousMeasure(ContinuousMeasure):
    @property
    def dimension(self) -> int:
        return 2


def test_high_dimensional_continuous_measure_fails_explicitly():
    with pytest.raises(NotImplementedError, match="continuous"):
        interpolate_support(
            np.zeros((2, 2), dtype=np.float64),
            TwoDimensionalContinuousMeasure(),
            np.array([0.5, 0.5], dtype=np.float64),
            eta=0.5,
        )


@pytest.mark.parametrize("algorithm_variant", ["interpolate_then_gossip", "gossip_then_interpolate"])
def test_continuous_runner_keeps_support_only_payload_and_avoids_discrete_ot(
    monkeypatch,
    algorithm_variant,
):
    def fail_discrete_ot(*_args, **_kwargs):
        raise AssertionError("continuous runs must not call the discrete OT solver")

    monkeypatch.setattr(interpolate_module, "compute_ot_plan", fail_discrete_ot)
    monkeypatch.setattr(metrics_module, "compute_ot_plan", fail_discrete_ot)
    runner = InterpolateThenGossipRunner(
        measures=[Uniform1D(0.0, 2.0), Uniform1D(2.0, 4.0)],
        initial_support=np.array([[0.0], [1.0]], dtype=np.float64),
        mixing_matrix=np.full((2, 2), 0.5, dtype=np.float64),
        gossip_steps=1,
        rounds=1,
        eta=0.5,
        algorithm_variant=algorithm_variant,
    )

    result = runner.run()
    round_result = result.history[0]

    assert round_result.communication_payload_shape == (2, 1)
    assert np.all(np.isfinite(round_result.interpolated_supports))
    assert np.all(np.isfinite(round_result.next_supports))
    assert np.isfinite(round_result.metrics["estimated_global_barycenter_objective"])
