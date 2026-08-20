from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import NormalDist

import numpy as np

from decentralized_wb.distributions import normalize_weights


_STANDARD_NORMAL = NormalDist()


class ContinuousMeasure:
    """Base class for continuous probability measures."""

    @property
    def dimension(self) -> int:
        raise NotImplementedError


class Continuous1DMeasure(ContinuousMeasure):
    """One-dimensional continuous measure with interval moment access."""

    @property
    def dimension(self) -> int:
        return 1

    def interval_moments(self, q_start: float, q_end: float) -> "IntervalMoments":
        """Return raw moments over the quantile interval [q_start, q_end]."""

        raise NotImplementedError


@dataclass(frozen=True)
class IntervalMoments:
    mass: float
    first_moment: float
    second_moment: float

    @property
    def conditional_mean(self) -> float:
        if not (self.mass > 0.0):
            return float("nan")
        return float(self.first_moment / self.mass)


@dataclass(frozen=True)
class ProjectionInfo1D:
    sorted_indices: np.ndarray
    interval_quantiles: np.ndarray
    cell_masses: np.ndarray


@dataclass(frozen=True)
class ContinuousProjectionResult:
    projected_support: np.ndarray
    info: ProjectionInfo1D


@dataclass(frozen=True)
class Uniform1D(Continuous1DMeasure):
    low: float = 0.0
    high: float = 1.0

    def __post_init__(self) -> None:
        low = float(self.low)
        high = float(self.high)
        if not (math.isfinite(low) and math.isfinite(high)):
            raise ValueError("Uniform1D bounds must be finite")
        if not high > low:
            raise ValueError("Uniform1D requires high > low")
        object.__setattr__(self, "low", low)
        object.__setattr__(self, "high", high)

    def quantile(self, q: float) -> float:
        q_value = _validate_quantile(q, name="q")
        return float(self.low + (self.high - self.low) * q_value)

    def interval_moments(self, q_start: float, q_end: float) -> IntervalMoments:
        start, end = _validate_quantile_interval(q_start, q_end)
        mass = end - start
        if mass <= 0.0:
            return IntervalMoments(mass=0.0, first_moment=0.0, second_moment=0.0)
        width = self.high - self.low
        x_start = self.low + width * start
        x_end = self.low + width * end
        first = 0.5 * (x_start + x_end) * mass
        second = ((x_end**3) - (x_start**3)) / (3.0 * width)
        return IntervalMoments(
            mass=float(mass),
            first_moment=float(first),
            second_moment=float(second),
        )


@dataclass(frozen=True)
class Gaussian1D(Continuous1DMeasure):
    mean: float = 0.0
    std: float = 1.0

    def __post_init__(self) -> None:
        mean = float(self.mean)
        std = float(self.std)
        if not math.isfinite(mean):
            raise ValueError("Gaussian1D mean must be finite")
        if not (math.isfinite(std) and std > 0.0):
            raise ValueError("Gaussian1D std must be finite and positive")
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "std", std)

    def quantile(self, q: float) -> float:
        q_value = _validate_quantile(q, name="q")
        z_value = _standard_quantile(q_value)
        return float(self.mean + self.std * z_value)

    def interval_moments(self, q_start: float, q_end: float) -> IntervalMoments:
        start, end = _validate_quantile_interval(q_start, q_end)
        mass = end - start
        if mass <= 0.0:
            return IntervalMoments(mass=0.0, first_moment=0.0, second_moment=0.0)

        alpha = _standard_quantile(start)
        beta = _standard_quantile(end)
        phi_alpha = _standard_pdf(alpha)
        phi_beta = _standard_pdf(beta)
        standard_first = phi_alpha - phi_beta
        standard_second = mass + _z_pdf_product(alpha) - _z_pdf_product(beta)

        mean = self.mean
        std = self.std
        first = mean * mass + std * standard_first
        second = (
            (mean * mean) * mass
            + 2.0 * mean * std * standard_first
            + (std * std) * standard_second
        )
        return IntervalMoments(
            mass=float(mass),
            first_moment=float(first),
            second_moment=float(max(second, 0.0)),
        )


@dataclass(frozen=True)
class Exponential1D(Continuous1DMeasure):
    loc: float = 0.0
    rate: float = 1.0

    def __post_init__(self) -> None:
        loc = float(self.loc)
        rate = float(self.rate)
        if not math.isfinite(loc):
            raise ValueError("Exponential1D loc must be finite")
        if not (math.isfinite(rate) and rate > 0.0):
            raise ValueError("Exponential1D rate must be finite and positive")
        object.__setattr__(self, "loc", loc)
        object.__setattr__(self, "rate", rate)

    def quantile(self, q: float) -> float:
        q_value = _validate_quantile(q, name="q")
        if q_value >= 1.0:
            return float("inf")
        return float(self.loc - math.log1p(-q_value) / self.rate)

    def interval_moments(self, q_start: float, q_end: float) -> IntervalMoments:
        start, end = _validate_quantile_interval(q_start, q_end)
        mass = end - start
        if mass <= 0.0:
            return IntervalMoments(mass=0.0, first_moment=0.0, second_moment=0.0)

        survival_start = 1.0 - start
        survival_end = 1.0 - end
        first_centered = (
            _exponential_first_antiderivative(survival_start)
            - _exponential_first_antiderivative(survival_end)
        ) / self.rate
        second_centered = (
            _exponential_second_antiderivative(survival_start)
            - _exponential_second_antiderivative(survival_end)
        ) / (self.rate * self.rate)
        first = self.loc * mass + first_centered
        second = (
            (self.loc * self.loc) * mass
            + 2.0 * self.loc * first_centered
            + second_centered
        )
        return IntervalMoments(
            mass=float(mass),
            first_moment=float(first),
            second_moment=float(max(second, 0.0)),
        )


def semi_discrete_projection_1d(
    bary_support: np.ndarray,
    bary_weights: np.ndarray,
    measure: Continuous1DMeasure,
) -> ContinuousProjectionResult:
    """Project 1D atomic support to a continuous measure by quantile mass cells."""

    support = np.asarray(bary_support, dtype=np.float64)
    if support.ndim != 2 or support.shape[1] != 1 or support.shape[0] <= 0:
        raise NotImplementedError("continuous semi-discrete projection is implemented only for support shape [m, 1]")
    if measure.dimension != 1:
        raise NotImplementedError("continuous semi-discrete projection is implemented only for 1D measures")
    if not np.all(np.isfinite(support)):
        raise ValueError("bary_support must contain only finite values")
    weights = normalize_weights(bary_weights, support.shape[0], name="bary_weights")

    sorted_indices = np.argsort(support[:, 0], kind="mergesort")
    sorted_weights = weights[sorted_indices]
    sorted_support = support[sorted_indices, 0]
    if sorted_support.shape[0] > 1 and np.any(np.diff(sorted_support) == 0.0):
        raise ValueError("continuous 1D projection does not support repeated 1D support locations")
    cumulative = np.concatenate(([0.0], np.cumsum(sorted_weights)))
    cumulative[0] = 0.0
    cumulative[-1] = 1.0

    projected_sorted = np.empty_like(sorted_support, dtype=np.float64)
    intervals = np.column_stack([cumulative[:-1], cumulative[1:]])
    cell_masses = np.empty_like(sorted_weights, dtype=np.float64)
    for pos, (q_start, q_end) in enumerate(intervals):
        moments = measure.interval_moments(float(q_start), float(q_end))
        cell_masses[pos] = moments.mass
        if moments.mass > 0.0:
            projected_value = moments.conditional_mean
        else:
            projected_value = float(sorted_support[pos])
        if not math.isfinite(projected_value):
            raise FloatingPointError("continuous projection produced a non-finite support location")
        projected_sorted[pos] = projected_value

    projected = np.empty_like(support, dtype=np.float64)
    projected[sorted_indices, 0] = projected_sorted
    return ContinuousProjectionResult(
        projected_support=projected,
        info=ProjectionInfo1D(
            sorted_indices=sorted_indices.astype(np.int64, copy=True),
            interval_quantiles=intervals.astype(np.float64, copy=True),
            cell_masses=cell_masses.astype(np.float64, copy=True),
        ),
    )


def semi_discrete_objective_1d(
    bary_support: np.ndarray,
    bary_weights: np.ndarray,
    measure: Continuous1DMeasure,
) -> float:
    """Compute exact 1D semi-discrete squared transport cost for diagnostics."""

    support = np.asarray(bary_support, dtype=np.float64)
    if support.ndim != 2 or support.shape[1] != 1 or support.shape[0] <= 0:
        raise NotImplementedError("continuous objective is implemented only for support shape [m, 1]")
    if not np.all(np.isfinite(support)):
        raise ValueError("bary_support must contain only finite values")
    weights = normalize_weights(bary_weights, support.shape[0], name="bary_weights")
    sorted_indices = np.argsort(support[:, 0], kind="mergesort")
    sorted_support = support[sorted_indices, 0]
    sorted_weights = weights[sorted_indices]
    cumulative = np.concatenate(([0.0], np.cumsum(sorted_weights)))
    cumulative[0] = 0.0
    cumulative[-1] = 1.0

    total = 0.0
    for z_value, q_start, q_end in zip(sorted_support, cumulative[:-1], cumulative[1:], strict=True):
        moments = measure.interval_moments(float(q_start), float(q_end))
        if moments.mass <= 0.0:
            continue
        cost = moments.second_moment - 2.0 * float(z_value) * moments.first_moment
        cost += float(z_value) * float(z_value) * moments.mass
        total += float(cost)
    return float(max(total, 0.0))


def _validate_quantile(value: float, *, name: str) -> float:
    q_value = float(value)
    if not math.isfinite(q_value):
        raise ValueError(f"{name} must be finite")
    if q_value < 0.0 or q_value > 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    return q_value


def _validate_quantile_interval(q_start: float, q_end: float) -> tuple[float, float]:
    start = _validate_quantile(q_start, name="q_start")
    end = _validate_quantile(q_end, name="q_end")
    if end < start:
        raise ValueError("q_end must be >= q_start")
    return start, end


def _standard_quantile(q_value: float) -> float:
    if q_value <= 0.0:
        return float("-inf")
    if q_value >= 1.0:
        return float("inf")
    return float(_STANDARD_NORMAL.inv_cdf(q_value))


def _standard_pdf(z_value: float) -> float:
    if not math.isfinite(float(z_value)):
        return 0.0
    return float(_STANDARD_NORMAL.pdf(float(z_value)))


def _z_pdf_product(z_value: float) -> float:
    if not math.isfinite(float(z_value)):
        return 0.0
    return float(z_value) * _standard_pdf(float(z_value))


def _exponential_first_antiderivative(survival: float) -> float:
    value = float(survival)
    if value <= 0.0:
        return 0.0
    return float(value * (1.0 - math.log(value)))


def _exponential_second_antiderivative(survival: float) -> float:
    value = float(survival)
    if value <= 0.0:
        return 0.0
    log_value = math.log(value)
    return float(value * (log_value * log_value - 2.0 * log_value + 2.0))
