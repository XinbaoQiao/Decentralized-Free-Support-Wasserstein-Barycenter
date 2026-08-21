from __future__ import annotations

import numpy as np
import ot

from decentralized_wb.centralized_fixed_support import (
    solve_centralized_fixed_support_lp,
)
from decentralized_wb.distributions import DiscreteMeasure


def _objective(
    support: np.ndarray, weights: np.ndarray, measures: list[DiscreteMeasure]
) -> float:
    values = []
    for measure in measures:
        cost = ot.dist(support, measure.support, metric="sqeuclidean")
        values.append(ot.emd2(weights, measure.weights, cost))
    return float(np.mean(values))


def test_sparse_lp_matches_brute_force_on_two_point_simplex() -> None:
    support = np.asarray([[0.0], [1.0]], dtype=np.float64)
    measures = [
        DiscreteMeasure(support=support, weights=np.asarray([0.9, 0.1])),
        DiscreteMeasure(support=support, weights=np.asarray([0.6, 0.4])),
        DiscreteMeasure(support=support, weights=np.asarray([0.2, 0.8])),
    ]
    result = solve_centralized_fixed_support_lp(support, measures)
    grid = np.linspace(0.0, 1.0, 10001)
    brute = min(
        _objective(support, np.asarray([value, 1.0 - value]), measures)
        for value in grid
    )

    assert result.success
    assert abs(result.weights.sum() - 1.0) <= 1.0e-10
    assert result.minimum_weight >= -1.0e-12
    assert result.maximum_equality_residual <= 1.0e-9
    assert abs(result.objective - brute) <= 1.0e-10
    assert abs(result.objective - _objective(support, result.weights, measures)) <= 1.0e-10


def test_sparse_lp_accepts_varying_measure_support_sizes() -> None:
    support = np.asarray([[0.0], [0.5], [1.0]], dtype=np.float64)
    measures = [
        DiscreteMeasure(
            support=np.asarray([[0.0], [1.0]]),
            weights=np.asarray([0.25, 0.75]),
        ),
        DiscreteMeasure(
            support=np.asarray([[0.0], [0.5], [1.0]]),
            weights=np.asarray([0.4, 0.2, 0.4]),
        ),
    ]
    result = solve_centralized_fixed_support_lp(support, measures)

    assert result.success
    assert result.variable_count == 3 + 3 * 2 + 3 * 3
    assert np.isfinite(result.objective)
    assert result.simplex_sum_error <= 1.0e-10
