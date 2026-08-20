"""Decentralized free-support Wasserstein barycenter utilities."""

from decentralized_wb.continuous import (
    Continuous1DMeasure,
    ContinuousMeasure,
    Exponential1D,
    Gaussian1D,
    Uniform1D,
    semi_discrete_objective_1d,
    semi_discrete_projection_1d,
)
from decentralized_wb.distributions import BarycenterState, DiscreteMeasure
from decentralized_wb.gossip import dense_A_power_gossip, gossip_message_passing
from decentralized_wb.graph import build_graph_topology
from decentralized_wb.initialization import initialize_support
from decentralized_wb.interpolate import (
    InterpolationResult,
    barycentric_projection,
    interpolate_support,
)
from decentralized_wb.mixing import build_mixing_matrix, check_mixing_matrix
from decentralized_wb.ot_solver import compute_ot_plan
from decentralized_wb.runner import InterpolateThenGossipRunner

__all__ = [
    "BarycenterState",
    "Continuous1DMeasure",
    "ContinuousMeasure",
    "DiscreteMeasure",
    "Exponential1D",
    "Gaussian1D",
    "InterpolationResult",
    "InterpolateThenGossipRunner",
    "Uniform1D",
    "barycentric_projection",
    "build_graph_topology",
    "build_mixing_matrix",
    "check_mixing_matrix",
    "compute_ot_plan",
    "dense_A_power_gossip",
    "gossip_message_passing",
    "initialize_support",
    "interpolate_support",
    "semi_discrete_objective_1d",
    "semi_discrete_projection_1d",
]
