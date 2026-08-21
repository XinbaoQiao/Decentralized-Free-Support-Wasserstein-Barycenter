from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, DrawingArea, HPacker, TextArea, VPacker
from matplotlib.patches import FancyArrowPatch
from matplotlib.ticker import MaxNLocator
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from decentralized_wb.figure7_bar import draw_figure7_style_bar_axis  # noqa: E402
from decentralized_wb.added_baseline_provenance import (  # noqa: E402
    artifact_record,
    validate_merged_provenance,
)


DEFAULT_METRICS = (
    PROJECT_ROOT
    / "outputs"
    / "appendix_supplement_staging"
    / "baseline_objective_curves_500"
    / "run"
    / "baseline_comparison_metrics.json"
)
FIGURE_FILENAME = "decentralized_baseline_wb_objective_curves.png"
SUMMARY_FILENAME = "baseline_objective_multiseed_metrics.json"
PAPER_TEX_FILENAME = "decentralized_baseline_wb_objective_curves_figure.tex"
OURS_METHOD_ID = "ours_decentralized_free_support_itg"
PLOT_CONVERGENCE_RELATIVE_GAP = 1.0e-3
EXPECTED_THREAD_ENVIRONMENT = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}
DISPLAY_ROUND_LIMIT = 160.0
# Frozen from the four-method Figure 3 that is embedded in the manuscript
# authority ZIP.  The controlled six-method rendering must not silently move
# the original axes when additional trajectories are overlaid.
ORIGINAL_OBJECTIVE_AXIS_LIMITS = (0.07309520803814361, 0.2394245074974851)
ORIGINAL_RUNTIME_AXIS_LIMITS = (-93.84792971003795, 922.8379754787574)
BAND_ALPHA = 0.30
BAND_BOUNDARY_ALPHA = 0.88
BAND_BOUNDARY_LINEWIDTH = 0.70
MEAN_CURVE_LINEWIDTH = 1.75
CURVE_FIGURE_WIDTH = 6.8
RUNTIME_FIGURE_WIDTH = 3.3
LEGEND_RESERVE_WIDTH = 3.4
COMBINED_FIGURE_WIDTH = CURVE_FIGURE_WIDTH + RUNTIME_FIGURE_WIDTH + LEGEND_RESERVE_WIDTH
COMBINED_FIGURE_HEIGHT = 4.35
AXIS_BOTTOM = 0.190
AXIS_HEIGHT = 0.715
AXIS_LABEL_FONTSIZE = 28.0
RUNTIME_AXIS_LABEL_FONTSIZE = 25.5
RUNTIME_TICK_FONTSIZE = 18.0
RUNTIME_METHOD_FONTSIZE = 17.0
SETTING_NOTE_FONTSIZE = 21.0
OURS_RED = "#b23a48"
IMPROVEMENT_COLOR = OURS_RED
IMPROVEMENT_LABEL_FONTSIZE = 25.0
PAPER_FONT_FAMILY = "Nimbus Roman"
matplotlib.rcParams.update({"font.family": "serif", "font.serif": [PAPER_FONT_FAMILY], "mathtext.fontset": "stix"})

DECENTRALIZED_METHOD_LABELS = {
    OURS_METHOD_ID: "Ours",
    "uribe_2018_distributed_agd": "Uribe et al.",
    "dvurechenskii_2018_apdsgd": "Dvurechenskii et al.",
    "kroshnin_2019_accelerated_dual": "Kroshnin et al.",
}
CONTROLLED_ADDED_METHOD_LABELS = {
    "baheri_2025_log_gossip_sinkhorn": "Baheri--Vahid",
    "zhang_2023_a2dwb": r"A$^2$DWB",
}
PLOTTABLE_METHOD_LABELS = {
    **DECENTRALIZED_METHOD_LABELS,
    **CONTROLLED_ADDED_METHOD_LABELS,
}
DEFAULT_METHOD_IDS = tuple(DECENTRALIZED_METHOD_LABELS)
CONTROLLED_ADDED_METHOD_IDS = tuple(CONTROLLED_ADDED_METHOD_LABELS)
ALL_PLOTTABLE_METHOD_IDS = tuple(PLOTTABLE_METHOD_LABELS)
NATIVE_INITIAL_METHOD_IDS = frozenset(CONTROLLED_ADDED_METHOD_IDS)
OMITTED_METHOD_IDS = set(CONTROLLED_ADDED_METHOD_IDS)
BAHERI_METHOD_ID = "baheri_2025_log_gossip_sinkhorn"
A2DWB_METHOD_ID = "zhang_2023_a2dwb"
ACTIVE_PLOTTABLE_METHOD_IDS = tuple(
    method_id
    for method_id in ALL_PLOTTABLE_METHOD_IDS
    if method_id != BAHERI_METHOD_ID
)
PROTOCOL_AMENDMENT_SCHEMA = "a2dwb_post_formal_protocol_amendment_provenance_v1"
METHOD_COLORS = {
    OURS_METHOD_ID: OURS_RED,
    "uribe_2018_distributed_agd": "#0072b2",
    "dvurechenskii_2018_apdsgd": "#d55e00",
    "kroshnin_2019_accelerated_dual": "#56b4e9",
}
CONTROLLED_ADDED_METHOD_COLORS = {
    "baheri_2025_log_gossip_sinkhorn": "#009e73",
    "zhang_2023_a2dwb": "#7a5195",
}
PLOTTABLE_METHOD_COLORS = {
    **METHOD_COLORS,
    **CONTROLLED_ADDED_METHOD_COLORS,
}
METHOD_MARKERS = {
    OURS_METHOD_ID: "^",
    "uribe_2018_distributed_agd": "s",
    "dvurechenskii_2018_apdsgd": "D",
    "kroshnin_2019_accelerated_dual": "o",
}
CONTROLLED_ADDED_METHOD_MARKERS = {
    "baheri_2025_log_gossip_sinkhorn": "P",
    "zhang_2023_a2dwb": "X",
}
PLOTTABLE_METHOD_MARKERS = {
    **METHOD_MARKERS,
    **CONTROLLED_ADDED_METHOD_MARKERS,
}
METHOD_LINESTYLES = {
    OURS_METHOD_ID: "-",
    "uribe_2018_distributed_agd": "--",
    "dvurechenskii_2018_apdsgd": "-.",
    "kroshnin_2019_accelerated_dual": ":",
}
CONTROLLED_ADDED_METHOD_LINESTYLES = {
    "baheri_2025_log_gossip_sinkhorn": (0, (4.0, 1.5, 1.0, 1.5)),
    "zhang_2023_a2dwb": (0, (1.0, 1.25)),
}
PLOTTABLE_METHOD_LINESTYLES = {
    **METHOD_LINESTYLES,
    **CONTROLLED_ADDED_METHOD_LINESTYLES,
}
METHOD_HATCHES = {
    OURS_METHOD_ID: "///",
    "uribe_2018_distributed_agd": r"\\\\",
    "dvurechenskii_2018_apdsgd": "xx",
    "kroshnin_2019_accelerated_dual": "..",
    BAHERI_METHOD_ID: "++",
    A2DWB_METHOD_ID: "---",
}

RUNTIME_METHOD_LABELS = {
    OURS_METHOD_ID: "Ours",
    "uribe_2018_distributed_agd": "Uribe",
    "dvurechenskii_2018_apdsgd": "Dvurechenskii",
    "kroshnin_2019_accelerated_dual": "Kroshnin",
    BAHERI_METHOD_ID: "Baheri--Vahid",
    A2DWB_METHOD_ID: r"A$^2$DWB",
}


def _best_baseline(method_values: dict[str, float]) -> tuple[str, float]:
    baseline_values = {
        method_id: float(value)
        for method_id, value in method_values.items()
        if method_id != OURS_METHOD_ID
    }
    if not baseline_values:
        raise ValueError("at least one baseline value is required")
    if not all(np.isfinite(value) and value > 0.0 for value in baseline_values.values()):
        raise ValueError("baseline values must be finite and positive")
    return min(baseline_values.items(), key=lambda item: item[1])


def _relative_reduction_percent(*, ours: float, reference: float) -> float:
    ours_value = float(ours)
    reference_value = float(reference)
    if not np.isfinite(ours_value) or not np.isfinite(reference_value) or reference_value <= 0.0:
        raise ValueError("comparison values must be finite and the reference must be positive")
    return 100.0 * (reference_value - ours_value) / reference_value


def _draw_split_comparison_indicator(
    ax: Any,
    *,
    x: float,
    reference_x: float,
    reference_value: float,
    ours_value: float,
    label: str,
    fontsize: float = IMPROVEMENT_LABEL_FONTSIZE,
    gap_fraction: float = 0.085,
    show_reference_arrow: bool = True,
    direction: str | None = None,
    interrupt_stem: bool = True,
    label_x_offset_points: float = 0.0,
) -> None:
    span = float(reference_value) - float(ours_value)
    if not np.isfinite(span):
        raise ValueError("split comparison indicator requires finite comparison values")
    if span <= 0.0:
        return
    label_y = float(ours_value) + 0.52 * span
    half_gap = float(gap_fraction) * span
    dash_style = (0, (2.4, 2.2))
    stem_segments = (
        [(reference_value, label_y + half_gap), (label_y - half_gap, ours_value)]
        if interrupt_stem
        else [(reference_value, ours_value)]
    )
    for start_y, end_y in stem_segments:
        ax.plot(
            [x, x],
            [start_y, end_y],
            color=IMPROVEMENT_COLOR,
            linewidth=1.65,
            linestyle=dash_style,
            dash_capstyle="round",
            zorder=7,
        )
    if show_reference_arrow:
        ax.plot(
            [x, reference_x],
            [reference_value, reference_value],
            color=IMPROVEMENT_COLOR,
            linewidth=1.45,
            linestyle=dash_style,
            dash_capstyle="round",
            zorder=7,
        )
        ax.scatter(
            [x, reference_x],
            [ours_value, reference_value],
            s=54.0,
            facecolor=IMPROVEMENT_COLOR,
            edgecolor="#ffffff",
            linewidth=0.8,
            clip_on=False,
            zorder=9,
        )
    else:
        ax.scatter(
            [x, x],
            [reference_value, ours_value],
            s=58.0,
            facecolor=IMPROVEMENT_COLOR,
            edgecolor="#ffffff",
            linewidth=0.8,
            clip_on=False,
            zorder=9,
        )
    label_lines = label.splitlines()
    if len(label_lines) != 2:
        raise ValueError("comparison labels must contain a title and percentage line")
    text_properties = {
        "color": IMPROVEMENT_COLOR,
        "fontfamily": PAPER_FONT_FAMILY,
        "fontsize": float(fontsize),
        "fontweight": "semibold",
    }
    title_box = TextArea(label_lines[0], textprops=text_properties)
    title_items: list[Any] = [title_box]
    if direction is not None:
        if direction not in {"up", "down"}:
            raise ValueError("comparison direction must be 'up' or 'down'")
        arrow_width = 0.44 * float(fontsize)
        arrow_height = 1.12 * float(fontsize)
        arrow_box = DrawingArea(arrow_width, arrow_height, 0.0, 0.0)
        arrow_x = 0.72 * arrow_width
        low_y = 0.08 * arrow_height
        high_y = 0.92 * arrow_height
        arrow_start = (arrow_x, low_y) if direction == "up" else (arrow_x, high_y)
        arrow_end = (arrow_x, high_y) if direction == "up" else (arrow_x, low_y)
        arrow_patch = FancyArrowPatch(
            arrow_start,
            arrow_end,
            arrowstyle="-|>",
            color=IMPROVEMENT_COLOR,
            linewidth=2.30,
            mutation_scale=0.68 * float(fontsize),
            shrinkA=0.0,
            shrinkB=0.0,
        )
        arrow_box.add_artist(arrow_patch)
        title_items.append(arrow_box)
    title_row = HPacker(children=title_items, align="center", pad=0.0, sep=-0.4)
    percentage_box = TextArea(label_lines[1], textprops=text_properties)
    label_box = VPacker(children=[title_row, percentage_box], align="center", pad=0.0, sep=0.4)
    label_artist = AnnotationBbox(
        label_box,
        (x, label_y),
        xybox=(float(label_x_offset_points), 0.0),
        xycoords="data",
        boxcoords="offset points",
        box_alignment=(0.5, 0.5),
        frameon=False,
        pad=0.0,
        annotation_clip=False,
    )
    label_artist.set_zorder(8)
    ax.add_artist(label_artist)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def _load_metrics(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("metrics JSON must be a mapping")
    return payload


def _padded_limits(values: list[float], *, minimum_floor: float | None = None) -> tuple[float, float]:
    finite = [float(item) for item in values if np.isfinite(float(item))]
    if not finite:
        return 0.0, 1.0
    low = min(finite)
    high = max(finite)
    if low == high:
        pad = max(abs(low) * 0.08, 1e-3)
    else:
        pad = 0.12 * (high - low)
    lower = low - pad
    upper = high + pad
    if minimum_floor is not None:
        lower = max(float(minimum_floor), lower)
    return lower, upper


def _style_axis(ax: Any) -> None:
    ax.grid(True, axis="both", color="#c3c3c3", linewidth=1.0, alpha=0.72)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor("#cfcfcf")
        spine.set_linewidth(1.0)
    ax.tick_params(axis="both", which="major", length=0, colors="#666666", pad=2)
    ax.tick_params(axis="x", which="minor", length=0)
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontfamily(PAPER_FONT_FAMILY)
        tick.set_fontsize(24.0)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))


def _resolve_method_ids(method_ids: list[str] | tuple[str, ...] | None) -> tuple[str, ...]:
    resolved = DEFAULT_METHOD_IDS if method_ids is None else tuple(str(item) for item in method_ids)
    if not resolved:
        raise ValueError("at least one plotted method is required")
    if len(set(resolved)) != len(resolved):
        raise ValueError("plotted method IDs must be unique")
    unknown = [method_id for method_id in resolved if method_id not in PLOTTABLE_METHOD_LABELS]
    if unknown:
        raise ValueError(f"unknown plotted methods: {', '.join(unknown)}")
    return resolved


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _validate_protocol_amendment(
    metric_payloads: list[dict[str, Any]],
) -> dict[str, Any]:
    amendments: list[dict[str, Any]] = []
    for index, metrics in enumerate(metric_payloads):
        seed = _metrics_seed(metrics, fallback_index=index)
        provenance_root = metrics.get("provenance_root")
        if not isinstance(provenance_root, dict):
            raise ValueError(
                f"curve metrics seed {seed} is missing its provenance root"
            )
        amendment = provenance_root.get("protocol_amendment")
        if not isinstance(amendment, dict):
            raise ValueError(
                f"seed {seed} controlled rendering is missing "
                "provenance_root.protocol_amendment"
            )
        amendments.append(copy.deepcopy(amendment))
    if not amendments or any(item != amendments[0] for item in amendments[1:]):
        raise ValueError(
            "provenance_root.protocol_amendment must be identical across every seed"
        )

    amendment = amendments[0]
    if amendment.get("schema") != PROTOCOL_AMENDMENT_SCHEMA:
        raise ValueError(
            "protocol_amendment.schema must identify the protocol-v2 "
            "post-formal amendment provenance contract"
        )
    for field in (
        "id",
        "status",
        "reason",
        "legacy_gate",
        "replacement_gate",
        "numerical_audit_protocol",
    ):
        if not isinstance(amendment.get(field), str) or not amendment[field]:
            raise ValueError(f"protocol_amendment.{field} must be a nonempty string")
    for field in (
        "gamma_reopened",
        "screening_or_ranking_reopened",
        "legacy_formal_metrics_reused_as_pass_evidence",
    ):
        if amendment.get(field) is not False:
            raise ValueError(f"protocol_amendment.{field} must be false")

    thresholds = amendment.get("numerical_audit_thresholds")
    if not isinstance(thresholds, dict) or not thresholds:
        raise ValueError(
            "protocol_amendment.numerical_audit_thresholds must be a nonempty mapping"
        )
    for name, value in thresholds.items():
        if (
            not isinstance(name, str)
            or not name
            or isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(float(value))
            or float(value) < 0.0
        ):
            raise ValueError(
                "protocol_amendment.numerical_audit_thresholds must contain "
                "nonnegative finite numeric thresholds"
            )

    qualification = amendment.get("qualification")
    if not isinstance(qualification, dict):
        raise ValueError("protocol_amendment.qualification must be a mapping")
    if not isinstance(qualification.get("artifact"), str) or not qualification["artifact"]:
        raise ValueError(
            "protocol_amendment.qualification.artifact must be a nonempty path"
        )
    if not _is_sha256(qualification.get("sha256")):
        raise ValueError("protocol_amendment.qualification.sha256 is invalid")

    failed_manifest = amendment.get("failed_formal_manifest")
    if not isinstance(failed_manifest, dict):
        raise ValueError("protocol_amendment.failed_formal_manifest must be a mapping")
    if (
        not isinstance(failed_manifest.get("artifact"), str)
        or not failed_manifest["artifact"]
    ):
        raise ValueError(
            "protocol_amendment.failed_formal_manifest.artifact must be a nonempty path"
        )
    if not _is_sha256(failed_manifest.get("sha256")):
        raise ValueError(
            "protocol_amendment.failed_formal_manifest.sha256 is invalid"
        )
    failed_seeds = failed_manifest.get("failed_seeds")
    if (
        not isinstance(failed_seeds, list)
        or not failed_seeds
        or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in failed_seeds)
        or len(set(failed_seeds)) != len(failed_seeds)
    ):
        raise ValueError(
            "protocol_amendment.failed_formal_manifest.failed_seeds must be "
            "a nonempty unique integer list"
        )

    for index, metrics in enumerate(metric_payloads):
        seed = _metrics_seed(metrics, fallback_index=index)
        provenance_root = dict(metrics["provenance_root"])
        root_qualification = provenance_root.get("qualification")
        if not isinstance(root_qualification, dict):
            raise ValueError(
                f"seed {seed} controlled rendering is missing qualification provenance"
            )
        if (
            qualification["artifact"] != root_qualification.get("artifact")
            or qualification["sha256"] != root_qualification.get("sha256")
        ):
            raise ValueError(
                f"seed {seed} protocol amendment qualification differs from "
                "provenance_root.qualification"
            )
    return amendment


def _ordered_decentralized_runs(
    metrics: dict[str, Any],
    method_ids: list[str] | tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    resolved_method_ids = _resolve_method_ids(method_ids)
    runs = list(metrics.get("runs", []))
    by_id = {str(item.get("method_id")): item for item in runs if isinstance(item, dict)}
    missing = [method_id for method_id in resolved_method_ids if method_id not in by_id]
    if missing:
        raise ValueError(f"missing decentralized runs: {', '.join(missing)}")
    unknown = sorted(set(by_id) - set(ALL_PLOTTABLE_METHOD_IDS))
    if unknown:
        raise ValueError(f"unexpected non-decentralized or unknown runs: {', '.join(unknown)}")
    return [by_id[method_id] for method_id in resolved_method_ids]


def _common_initial_objective(metrics: dict[str, Any]) -> float:
    common = dict(metrics.get("common_initialization", {}))
    if "initial_wb_objective" not in common:
        raise ValueError("metrics missing common_initialization.initial_wb_objective")
    return float(common["initial_wb_objective"])


def _trajectory_arrays(run: dict[str, Any], *, initial_objective: float) -> tuple[np.ndarray, np.ndarray]:
    trajectory = dict(run.get("trajectory", {}))
    rounds = np.asarray([int(item) for item in trajectory.get("rounds", [])], dtype=np.float64)
    values = np.asarray([float(item) for item in trajectory.get("objective_values", [])], dtype=np.float64)
    if rounds.shape != values.shape:
        raise ValueError(f"round/objective length mismatch for {run.get('method_id')}")
    if rounds.size == 0:
        raise ValueError(f"empty trajectory for {run.get('method_id')}")
    method_id = str(run.get("method_id"))
    if method_id in NATIVE_INITIAL_METHOD_IDS and rounds[0] != 0.0:
        raise ValueError(f"{method_id} must record its native round-zero readout")
    if rounds[0] != 0.0:
        rounds = np.concatenate([np.asarray([0.0], dtype=np.float64), rounds])
        values = np.concatenate([np.asarray([float(initial_objective)], dtype=np.float64), values])
    return rounds, values


def _baheri_communication_trace(run: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    trajectory = dict(run.get("trajectory", {}))
    outer_rounds = np.asarray(
        [int(value) for value in trajectory.get("rounds", [])],
        dtype=np.int64,
    )
    outer_values = np.asarray(
        [float(value) for value in trajectory.get("objective_values", [])],
        dtype=np.float64,
    )
    outer_display_rounds = np.asarray(
        [
            float(value)
            for value in trajectory.get("cumulative_communication_rounds", [])
        ],
        dtype=np.float64,
    )
    if (
        outer_rounds.size == 0
        or outer_rounds.shape != outer_values.shape
        or outer_rounds.shape != outer_display_rounds.shape
        or not np.array_equal(
            outer_rounds,
            np.arange(outer_rounds.size, dtype=np.int64),
        )
        or not bool(np.all(np.isfinite(outer_values)))
        or not bool(np.all(np.isfinite(outer_display_rounds)))
        or outer_display_rounds[0] != 0.0
        or np.any(np.diff(outer_display_rounds) <= 0.0)
    ):
        raise ValueError(
            "Baheri--Vahid outer checkpoints must align with cumulative "
            "communication Rounds"
        )
    trace = trajectory.get("communication_checkpoints")
    if not isinstance(trace, dict):
        return outer_display_rounds, outer_values
    if trace.get("schema") != "baheri_post_gossip_objective_trace_v2":
        raise ValueError("Baheri--Vahid communication trace schema is unsupported")
    rounds = np.asarray(
        [float(value) for value in trace.get("rounds", [])],
        dtype=np.float64,
    )
    values = np.asarray(
        [float(value) for value in trace.get("objective_values", [])],
        dtype=np.float64,
    )
    if rounds.shape != values.shape or rounds.size == 0:
        raise ValueError("Baheri--Vahid communication trace rounds/objectives must be aligned")
    if (
        not bool(np.all(np.isfinite(rounds)))
        or not bool(np.all(np.isfinite(values)))
        or rounds[0] != 0.0
        or not np.array_equal(
            rounds,
            np.arange(rounds.size, dtype=np.float64),
        )
    ):
        raise ValueError(
            "Baheri--Vahid communication trace must contain every integer Round "
            "from 0 with no gaps"
        )
    aligned_fields = (
        "consensus_residual",
        "native_outer_rounds",
        "phases",
        "inner_steps",
        "terminal_outer_checkpoint",
        "cumulative_directed_messages",
        "objective_evaluation_seconds",
    )
    for field in aligned_fields:
        raw = trace.get(field)
        if not isinstance(raw, list) or len(raw) != rounds.size:
            raise ValueError(
                f"Baheri--Vahid communication trace field {field} is not checkpoint-aligned"
            )
    if trace.get("objective_source") != "fixed_support_eval_emd":
        raise ValueError("Baheri--Vahid communication trace must use exact-EMD evaluation")
    if (
        trace.get("readout_type") != "offline_network_mean"
        or trace.get("centralized_at_evaluation") is not True
        or trace.get("fed_back_into_algorithm") is not False
        or trace.get(
            "additional_diagnostic_evaluation_overhead_excluded_from_algorithm_runtime"
        )
        is not True
    ):
        raise ValueError("Baheri--Vahid communication trace readout audit is incomplete")
    evaluation_seconds = np.asarray(
        [float(value) for value in trace["objective_evaluation_seconds"]],
        dtype=np.float64,
    )
    if (
        not bool(np.all(np.isfinite(evaluation_seconds)))
        or np.any(evaluation_seconds < 0.0)
    ):
        raise ValueError(
            "Baheri--Vahid communication trace evaluation times must be finite and nonnegative"
        )
    messages_per_round = int(
        dict(run.get("communication", {})).get(
            "num_directed_messages_per_gossip",
            0,
        )
    )
    messages = np.asarray(
        [int(value) for value in trace["cumulative_directed_messages"]],
        dtype=np.int64,
    )
    if messages_per_round <= 0 or not np.allclose(
        rounds,
        messages.astype(np.float64) / float(messages_per_round),
        rtol=0.0,
        atol=1.0e-12,
    ):
        raise ValueError(
            "Baheri--Vahid communication trace rounds do not match audited directed messages"
        )

    native_outer_rounds = np.asarray(
        [int(value) for value in trace["native_outer_rounds"]],
        dtype=np.int64,
    )
    terminal = np.asarray(
        [bool(value) for value in trace["terminal_outer_checkpoint"]],
        dtype=np.bool_,
    )
    terminal_indices = np.flatnonzero(terminal)
    if (
        terminal_indices.size != outer_rounds.size
        or not np.array_equal(native_outer_rounds[terminal_indices], outer_rounds)
        or not np.allclose(
            rounds[terminal_indices],
            outer_display_rounds,
            rtol=0.0,
            atol=1.0e-12,
        )
        or not np.allclose(
            values[terminal_indices],
            outer_values,
            rtol=0.0,
            atol=1.0e-12,
        )
    ):
        raise ValueError(
            "Baheri--Vahid communication trace terminal checkpoints must exactly "
            "match the outer trajectory"
        )
    extra = dict(run.get("extra", {}))
    communication = dict(run.get("communication", {}))
    completed_outer_rounds = int(extra.get("completed_rounds", -1))
    stop_round = float(communication.get("communication_round_equivalents", np.nan))
    stopping = dict(extra.get("outer_stopping_semantics", {}))
    if (
        completed_outer_rounds != int(outer_rounds[-1])
        or native_outer_rounds[-1] != completed_outer_rounds
        or not bool(terminal[-1])
        or rounds[-1] != outer_display_rounds[-1]
        or not np.isfinite(stop_round)
        or not np.isclose(rounds[-1], stop_round, rtol=0.0, atol=1.0e-12)
        or stopping.get("post_stop_updates") is not False
    ):
        raise ValueError(
            "Baheri--Vahid communication trace must end at the recorded stop "
            "with no post-stop checkpoint"
        )
    return outer_display_rounds, outer_values


def _curve_trajectory_arrays(
    run: dict[str, Any],
    *,
    initial_objective: float,
) -> tuple[np.ndarray, np.ndarray]:
    if str(run.get("method_id")) == BAHERI_METHOD_ID:
        rounds, values = _baheri_communication_trace(run)
        if not np.isclose(
            values[0],
            float(initial_objective),
            rtol=0.0,
            atol=1.0e-12,
        ):
            raise ValueError(
                "Baheri--Vahid Round 0 must be the actual shared-uniform "
                "initialization used by every Figure 3 method"
            )
        return rounds, values
    native_rounds, values = _trajectory_arrays(
        run,
        initial_objective=initial_objective,
    )
    return _communication_rounds(run, native_rounds), values


def _curve_plot_segments(
    run: dict[str, Any],
    rounds: np.ndarray,
) -> list[np.ndarray]:
    """Return one continuous segment over observed checkpoints."""

    del run
    return [np.arange(rounds.size, dtype=np.int64)]


def _communication_rounds(run: dict[str, Any], native_rounds: np.ndarray) -> np.ndarray:
    """Map audited checkpoints to the manuscript's preserved ``Round`` axis.

    The original four trajectories keep their published Figure 3 coordinates.
    Baheri--Vahid is the exceptional nested method: the event-triggered
    broadcast supplies the first synchronous inner step and is therefore
    charged exactly once; each continuation gossip step advances the normalized
    communication-round coordinate once. A2DWB already reports one normalized
    full-network communication sweep per native checkpoint; its round-zero
    cache priming is charged in the resource audit but is kept at x=0 so the
    original coordinate system is not shifted.
    """

    method_id = str(run.get("method_id"))
    if method_id not in CONTROLLED_ADDED_METHOD_IDS:
        return native_rounds.astype(np.float64, copy=False)
    trajectory = dict(run.get("trajectory", {}))
    raw_messages = trajectory.get("cumulative_directed_messages")
    if not isinstance(raw_messages, list) or len(raw_messages) != native_rounds.size:
        raise ValueError(f"{method_id} requires checkpoint-aligned cumulative directed messages")
    messages = np.asarray([int(value) for value in raw_messages], dtype=np.int64)
    if np.any(messages < 0) or np.any(np.diff(messages) < 0):
        raise ValueError(f"{method_id} cumulative directed messages must be nonnegative and monotone")
    communication = dict(run.get("communication", {}))
    if method_id == BAHERI_METHOD_ID:
        # Historical protocol-v2 payloads label the total as inner-gossip
        # messages and also expose the event subset separately.  In the frozen
        # all-active run that total already equals event + continuation work;
        # adding the subset here would double-charge every outer event.
        messages_per_round = int(communication.get("num_directed_messages_per_gossip", 0))
        offset = 0
    else:
        messages_per_round = int(communication.get("num_directed_messages_per_sweep", 0))
        offset = int(communication.get("initialization_directed_messages", -1))
        if messages.size and messages[0] != offset:
            raise ValueError("A2DWB round-zero communication does not match its initialization audit")
    if messages_per_round <= 0:
        raise ValueError(f"{method_id} has no positive directed-message divisor")
    numerators = messages - offset
    if np.any(numerators < 0) or np.any(numerators % messages_per_round != 0):
        raise ValueError(f"{method_id} communication checkpoints are not whole displayed rounds")
    displayed = numerators // messages_per_round
    if np.any(np.diff(displayed) <= 0):
        raise ValueError(f"{method_id} displayed communication rounds must be strictly increasing")
    return displayed.astype(np.float64)


def _objective_convergence_index(
    values: np.ndarray,
    *,
    relative_gap: float = PLOT_CONVERGENCE_RELATIVE_GAP,
) -> int | None:
    if values.size == 0 or not bool(np.all(np.isfinite(values))):
        raise ValueError("objective trajectory must be nonempty and finite")
    best = float(np.min(values))
    scale = max(abs(best), np.finfo(np.float64).eps)
    normalized_gap = (values - best) / scale
    within_neighborhood = normalized_gap <= float(relative_gap)
    stable_from_round = np.logical_and.accumulate(within_neighborhood[::-1])[::-1]
    hits = np.flatnonzero(stable_from_round)
    return int(hits[0]) if hits.size else None


def _objective_convergence_round(
    rounds: np.ndarray,
    values: np.ndarray,
    *,
    relative_gap: float = PLOT_CONVERGENCE_RELATIVE_GAP,
) -> float | None:
    if rounds.shape != values.shape or rounds.size == 0:
        raise ValueError("rounds and values must be nonempty arrays with matching shapes")
    index = _objective_convergence_index(values, relative_gap=relative_gap)
    return None if index is None else float(rounds[index])


def _uses_baheri_native_projective_stop(run: dict[str, Any]) -> bool:
    """Whether the final Baheri checkpoint is its recorded algorithmic stop."""

    if str(run.get("method_id")) != BAHERI_METHOD_ID:
        return False
    extra = dict(run.get("extra", {}))
    reason = str(extra.get("stopping_reason", "")).lower()
    return (
        extra.get("converged") is True
        and extra.get("convergence_metric")
        == "projective_log_scaling_residual"
        and "tolerance" in reason
    )


def _metrics_seed(metrics: dict[str, Any], *, fallback_index: int) -> int:
    resolved_config = dict(metrics.get("resolved_config", {}))
    if "seed" in resolved_config:
        return int(resolved_config["seed"])
    metadata = dict(dict(metrics.get("measure_setting", {})).get("metadata", {}))
    if "data_seed" in metadata:
        return int(metadata["data_seed"])
    return int(fallback_index)


def _run_by_method(metrics: dict[str, Any], method_id: str) -> dict[str, Any]:
    for run in metrics.get("runs", []):
        if isinstance(run, dict) and str(run.get("method_id")) == str(method_id):
            return run
    raise ValueError(f"missing run for method {method_id}")


def _interpolate_to_reference(rounds: np.ndarray, values: np.ndarray, reference_rounds: np.ndarray) -> np.ndarray:
    if rounds.shape == reference_rounds.shape and bool(np.allclose(rounds, reference_rounds)):
        return values.astype(np.float64, copy=False)
    return np.interp(reference_rounds, rounds, values).astype(np.float64, copy=False)


def _aggregate_method_trajectories(
    metric_payloads: list[dict[str, Any]], method_id: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    samples: list[np.ndarray] = []
    reference_rounds: np.ndarray | None = None
    for metrics in metric_payloads:
        run = _run_by_method(metrics, method_id)
        rounds, values = _curve_trajectory_arrays(
            run,
            initial_objective=_common_initial_objective(metrics),
        )
        if reference_rounds is None:
            reference_rounds = rounds
            samples.append(values)
            continue
        if method_id == BAHERI_METHOD_ID and not np.array_equal(
            rounds,
            reference_rounds,
        ):
            raise ValueError(
                "Baheri--Vahid completed outer checkpoints must align across seeds; "
                "interpolation is not permitted"
            )
        samples.append(_interpolate_to_reference(rounds, values, reference_rounds))
    if reference_rounds is None or not samples:
        raise ValueError(f"no trajectories for method {method_id}")
    stacked = np.vstack(samples).astype(np.float64, copy=False)
    mean = np.mean(stacked, axis=0)
    std = np.std(stacked, axis=0, ddof=1) if stacked.shape[0] > 1 else np.zeros_like(mean)
    return reference_rounds, mean, std, stacked


def _payloads_by_seed(metric_payloads: list[dict[str, Any]], *, source: str) -> dict[int, dict[str, Any]]:
    by_seed: dict[int, dict[str, Any]] = {}
    for index, metrics in enumerate(metric_payloads):
        seed = _metrics_seed(metrics, fallback_index=index)
        if seed in by_seed:
            raise ValueError(f"duplicate seed {seed} in {source}")
        by_seed[seed] = metrics
    return by_seed


def _attach_baheri_inner_diagnostics(
    metric_payloads: list[dict[str, Any]],
    diagnostic_paths: list[Path] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Attach verified short replays without changing formal outer-run evidence."""

    if diagnostic_paths is None:
        raise ValueError(
            "six-curve rendering requires five independent Baheri--Vahid "
            "--baheri-inner-metrics artifacts; embedded or interpolated traces "
            "are not accepted"
        )
    if len(diagnostic_paths) != len(metric_payloads):
        raise ValueError(
            "Baheri--Vahid diagnostic metric count must match the formal curve metric count"
        )
    diagnostic_payloads = [_load_metrics(path) for path in diagnostic_paths]
    diagnostics_by_seed = _payloads_by_seed(
        diagnostic_payloads,
        source="Baheri--Vahid inner diagnostic metrics",
    )
    formal_by_seed = _payloads_by_seed(
        metric_payloads,
        source="formal curve metrics",
    )
    if set(diagnostics_by_seed) != set(formal_by_seed):
        raise ValueError(
            "Baheri--Vahid inner diagnostic and formal curve seed sets differ"
        )
    path_by_seed = {
        _metrics_seed(payload, fallback_index=index): path
        for index, (path, payload) in enumerate(
            zip(diagnostic_paths, diagnostic_payloads)
        )
    }
    attached = copy.deepcopy(metric_payloads)
    attached_by_seed = _payloads_by_seed(attached, source="attached curve metrics")
    records: list[dict[str, Any]] = []

    for seed in sorted(formal_by_seed):
        formal_metrics = formal_by_seed[seed]
        diagnostic_metrics = diagnostics_by_seed[seed]
        formal_config = dict(formal_metrics.get("resolved_config", {}))
        diagnostic_config = dict(diagnostic_metrics.get("resolved_config", {}))
        for field in (
            "measure_setting",
            "fixed_support",
            "graph",
            "evaluation",
            "execution",
        ):
            if diagnostic_config.get(field) != formal_config.get(field):
                raise ValueError(
                    f"seed {seed} Baheri--Vahid diagnostic {field} differs from the formal run"
                )
        formal_budget = dict(formal_config.get("budget", {}))
        diagnostic_budget = dict(diagnostic_config.get("budget", {}))
        if (
            formal_budget.get("gossip_steps")
            != diagnostic_budget.get("gossip_steps")
            or formal_budget.get("convergence")
            != diagnostic_budget.get("convergence")
            or int(diagnostic_budget.get("rounds", -1)) != 3
        ):
            raise ValueError(
                f"seed {seed} Baheri--Vahid diagnostic budget is not the frozen three-cycle replay"
            )
        formal_baheri = dict(
            dict(formal_config.get("baselines", {})).get(BAHERI_METHOD_ID, {})
        )
        diagnostic_baheri = dict(
            dict(diagnostic_config.get("baselines", {})).get(
                BAHERI_METHOD_ID,
                {},
            )
        )
        monitor_limit = diagnostic_baheri.pop(
            "inner_objective_monitoring_round_limit",
            None,
        )
        if (
            float(monitor_limit) != 177.0
            or diagnostic_baheri != formal_baheri
            or diagnostic_config.get("claim_tier")
            != "controlled_baseline_diagnostic"
        ):
            raise ValueError(
                f"seed {seed} Baheri--Vahid diagnostic algorithm settings differ from the formal run"
            )
        diagnostic_thread_environment = dict(
            diagnostic_metrics.get("thread_environment", {})
        )
        if (
            any(
                diagnostic_thread_environment.get(key) != value
                for key, value in EXPECTED_THREAD_ENVIRONMENT.items()
            )
            or diagnostic_thread_environment.get("CUDA_VISIBLE_DEVICES") not in {
                None,
                "",
            }
        ):
            raise ValueError(
                f"seed {seed} Baheri--Vahid diagnostic thread environment mismatch"
            )
        diagnostic_runs = [
            run
            for run in diagnostic_metrics.get("runs", [])
            if isinstance(run, dict)
        ]
        if (
            len(diagnostic_runs) != 1
            or str(diagnostic_runs[0].get("method_id")) != BAHERI_METHOD_ID
        ):
            raise ValueError(
                f"seed {seed} diagnostic must contain only the Baheri--Vahid replay"
            )
        formal_run = _run_by_method(formal_metrics, BAHERI_METHOD_ID)
        diagnostic_run = diagnostic_runs[0]
        trace_rounds, trace_values = _baheri_communication_trace(diagnostic_run)
        expected_trace_rounds = np.arange(178, dtype=np.float64)
        if not np.array_equal(trace_rounds, expected_trace_rounds):
            raise ValueError(
                f"seed {seed} Baheri--Vahid diagnostic must record every Round 0..177"
            )
        trace = dict(
            dict(diagnostic_run.get("trajectory", {})).get(
                "communication_checkpoints",
                {},
            )
        )
        expected_phases = ["initial"]
        expected_inner_steps = [0]
        expected_outer_rounds = [0]
        expected_terminal = [True]
        for outer_round in range(1, 4):
            for inner_step in range(1, 60):
                expected_phases.append("inner_gossip")
                expected_inner_steps.append(inner_step)
                expected_outer_rounds.append(outer_round)
                expected_terminal.append(inner_step == 59)
        if (
            trace.get("phases") != expected_phases
            or trace.get("inner_steps") != expected_inner_steps
            or trace.get("native_outer_rounds") != expected_outer_rounds
            or trace.get("terminal_outer_checkpoint") != expected_terminal
        ):
            raise ValueError(
                f"seed {seed} Baheri--Vahid diagnostic phase sequence is incomplete"
            )
        diagnostic_outer_rounds, diagnostic_outer_values = _trajectory_arrays(
            diagnostic_run,
            initial_objective=_common_initial_objective(diagnostic_metrics),
        )
        formal_outer_rounds, formal_outer_values = _trajectory_arrays(
            formal_run,
            initial_objective=_common_initial_objective(formal_metrics),
        )
        if (
            not np.array_equal(diagnostic_outer_rounds, np.arange(4))
            or not np.array_equal(formal_outer_rounds[:4], np.arange(4))
            or not np.allclose(
                diagnostic_outer_values,
                trace_values[[0, 59, 118, 177]],
                rtol=1.0e-12,
                atol=1.0e-12,
            )
            or not np.allclose(
                diagnostic_outer_values,
                formal_outer_values[:4],
                rtol=1.0e-12,
                atol=1.0e-12,
            )
        ):
            raise ValueError(
                f"seed {seed} Baheri--Vahid diagnostic endpoints do not match formal outer checkpoints"
            )
        diagnostic_extra = dict(diagnostic_run.get("extra", {}))
        formal_extra = dict(formal_run.get("extra", {}))
        if (
            diagnostic_extra.get("actual_inner_steps_per_round") != [59, 59, 59]
            or formal_extra.get("actual_inner_steps_per_round", [])[:3]
            != [59, 59, 59]
            or diagnostic_extra.get("active_broadcasts_per_round")
            != [1024, 1024, 1024]
            or formal_extra.get("active_broadcasts_per_round", [])[:3]
            != [1024, 1024, 1024]
        ):
            raise ValueError(
                f"seed {seed} Baheri--Vahid diagnostic communication prefix differs from formal evidence"
            )
        diagnostic_computation = dict(diagnostic_run.get("computation", {}))
        diagnostic_runtime = dict(diagnostic_run.get("runtime", {}))
        objective_entries_per_evaluation = int(
            diagnostic_computation.get(
                "objective_cost_entries_per_evaluation",
                -1,
            )
        )
        monitored_seconds = float(
            diagnostic_runtime.get(
                "monitored_checkpoint_objective_evaluation_seconds",
                -1.0,
            )
        )
        additional_seconds = float(
            diagnostic_runtime.get(
                "additional_diagnostic_objective_evaluation_seconds",
                -1.0,
            )
        )
        if (
            int(diagnostic_computation.get("monitored_checkpoint_eval_count", -1))
            != 178
            or int(
                diagnostic_computation.get(
                    "reused_formal_outer_eval_count",
                    -1,
                )
            )
            != 4
            or int(
                diagnostic_computation.get(
                    "additional_diagnostic_eval_count",
                    -1,
                )
            )
            != 174
            or objective_entries_per_evaluation <= 0
            or int(
                diagnostic_computation.get(
                    "additional_diagnostic_objective_cost_entries",
                    -1,
                )
            )
            != 174 * objective_entries_per_evaluation
            or diagnostic_computation.get(
                "additional_diagnostic_objective_cost_excluded_from_algorithm_resources"
            )
            is not True
            or diagnostic_runtime.get(
                "additional_diagnostic_objective_overhead_excluded"
            )
            is not True
            or not np.isfinite(monitored_seconds)
            or not np.isfinite(additional_seconds)
            or monitored_seconds < additional_seconds
            or additional_seconds < 0.0
        ):
            raise ValueError(
                f"seed {seed} Baheri--Vahid diagnostic overhead exclusion audit is incomplete"
            )
        attached_run = _run_by_method(
            attached_by_seed[seed],
            BAHERI_METHOD_ID,
        )
        attached_run["trajectory"]["communication_checkpoints"] = copy.deepcopy(
            trace
        )
        records.append(
            {
                "seed": int(seed),
                **artifact_record(path_by_seed[seed]),
                "matched_formal_native_outer_rounds": [0, 1, 2, 3],
                "matched_display_rounds": [0, 59, 118, 177],
                "max_endpoint_absolute_error": float(
                    np.max(
                        np.abs(
                            diagnostic_outer_values
                            - formal_outer_values[:4]
                        )
                    )
                ),
            }
        )
    return attached, {
        "schema": "baheri_post_gossip_objective_diagnostic_provenance_v2",
        "source": "deterministic_three_outer_cycle_post_gossip_replay",
        "objective_display_grid": "real_post_gossip_communication_checkpoints",
        "convergence_grid": "completed_native_outer_checkpoints",
        "readout": "offline_network_mean_primal_consensus_diagnostic",
        "rendering": "segmented_by_native_outer_round_without_cross_cycle_connections",
        "diagnostic_objective_evaluation_overhead": (
            "excluded_from_runtime_and_resource_table"
        ),
        "records": records,
    }


def _validate_convergence_timing_config(metrics: dict[str, Any], *, seed: int) -> None:
    resolved = dict(metrics.get("resolved_config", {}))
    convergence = dict(metrics.get("convergence_policy", {}))
    if not bool(convergence.get("enabled", False)):
        raise ValueError(f"seed {seed} controlled timing run must record its original stopping policy")
    thread_environment = dict(metrics.get("thread_environment", {}))
    if thread_environment != EXPECTED_THREAD_ENVIRONMENT:
        raise ValueError(f"seed {seed} convergence timing thread environment mismatch: {thread_environment}")


def _normalized_timing_comparison_config(metrics: dict[str, Any]) -> dict[str, Any]:
    resolved = copy.deepcopy(dict(metrics.get("resolved_config", {})))
    resolved.pop("output_dir", None)
    resolved.pop("timing_target_policy", None)
    resolved.pop("claim_tier", None)
    resolved.pop("requested_change", None)
    budget = resolved.get("budget")
    if isinstance(budget, dict):
        budget.pop("convergence", None)
    baselines = resolved.get("baselines")
    if isinstance(baselines, dict):
        for baseline in baselines.values():
            if isinstance(baseline, dict):
                baseline.pop("rounds", None)
                baseline.pop("enabled", None)
        for controlled_method_id in CONTROLLED_ADDED_METHOD_IDS:
            baselines.pop(controlled_method_id, None)
    return resolved


def _validate_curve_timing_config_pair(
    curve_metrics: dict[str, Any], timing_metrics: dict[str, Any], *, seed: int
) -> None:
    curve_config = _normalized_timing_comparison_config(curve_metrics)
    timing_config = _normalized_timing_comparison_config(timing_metrics)
    if curve_config != timing_config:
        raise ValueError(
            f"seed {seed} timing resolved_config differs outside output_dir, timing_target_policy, "
            "merge provenance metadata, budget.convergence, per-method target rounds/enabled flags, "
            "or controlled curve-only methods"
        )


def _convergence_time_sample(
    curve_metrics: dict[str, Any],
    timing_metrics: dict[str, Any],
    method_id: str,
) -> tuple[int, float, int, int, int, bool]:
    seed = _metrics_seed(curve_metrics, fallback_index=-1)
    _validate_curve_timing_config_pair(curve_metrics, timing_metrics, seed=seed)
    curve_run = _run_by_method(curve_metrics, method_id)
    timing_run = _run_by_method(timing_metrics, method_id)
    curve_rounds, curve_values = _trajectory_arrays(
        curve_run,
        initial_objective=_common_initial_objective(curve_metrics),
    )
    timing_rounds, timing_values = _trajectory_arrays(
        timing_run,
        initial_objective=_common_initial_objective(timing_metrics),
    )
    stable_round = _objective_convergence_round(curve_rounds, curve_values)
    stable_observed = stable_round is not None
    observation_round = (
        int(round(float(curve_rounds[-1])))
        if stable_round is None
        else int(round(stable_round))
    )
    timing_extra = dict(timing_run.get("extra", {}))
    observed_timing_rounds = int(timing_extra.get("completed_rounds", -1))
    if observed_timing_rounds <= 0:
        raise ValueError(f"seed {seed} method {method_id} controlled timing run has no completed rounds")
    if timing_rounds.size > curve_rounds.size or not np.array_equal(
        timing_rounds,
        curve_rounds[: timing_rounds.size],
    ):
        raise ValueError(f"seed {seed} method {method_id} timing rounds do not match the full trajectory")
    if not np.allclose(
        timing_values,
        curve_values[: timing_values.size],
        rtol=1.0e-12,
        atol=1.0e-12,
    ):
        raise ValueError(f"seed {seed} method {method_id} timing trajectory differs from the full trajectory")
    observed_seconds = float(dict(timing_run.get("runtime", {})).get("total_seconds", float("nan")))
    if not np.isfinite(observed_seconds) or observed_seconds < 0.0:
        raise ValueError(f"invalid convergence time for seed {seed} method {method_id}")
    seconds = observed_seconds * float(observation_round) / float(observed_timing_rounds)
    communication = dict(curve_run.get("communication", {}))
    computation = dict(curve_run.get("computation", {}))
    full_rounds = int(communication.get("rounds", -1))
    if full_rounds <= 0 or int(computation.get("rounds", -1)) != full_rounds:
        raise ValueError(f"seed {seed} method {method_id} full-run resource rounds mismatch")
    full_communication_bytes = int(communication.get("communication_bytes", -1))
    full_communication_scalars = int(communication.get("communication_scalars", -1))
    full_compute_entries = int(computation.get("training_cost_entries", -1)) + int(
        computation.get("objective_cost_entries", -1)
    )
    if min(full_communication_bytes, full_communication_scalars, full_compute_entries) < 0:
        raise ValueError(f"invalid convergence resource accounting for seed {seed} method {method_id}")
    communication_bytes = full_communication_bytes * observation_round // full_rounds
    communication_scalars = full_communication_scalars * observation_round // full_rounds
    compute_entries = full_compute_entries * observation_round // full_rounds
    if (
        communication_bytes * full_rounds != full_communication_bytes * observation_round
        or communication_scalars * full_rounds != full_communication_scalars * observation_round
        or compute_entries * full_rounds != full_compute_entries * observation_round
    ):
        raise ValueError(f"seed {seed} method {method_id} resource totals are not exactly round-linear")
    return (
        observation_round,
        seconds,
        communication_bytes,
        communication_scalars,
        compute_entries,
        stable_observed,
    )


def _aggregate_method_convergence_time(
    curve_payloads: list[dict[str, Any]],
    timing_by_seed: dict[int, dict[str, Any]],
    method_id: str,
) -> tuple[
    float,
    float,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    round_samples: list[int] = []
    time_samples: list[float] = []
    communication_byte_samples: list[int] = []
    communication_scalar_samples: list[int] = []
    compute_entry_samples: list[int] = []
    stable_observed_samples: list[bool] = []
    for index, curve_metrics in enumerate(curve_payloads):
        seed = _metrics_seed(curve_metrics, fallback_index=index)
        timing_metrics = timing_by_seed.get(seed)
        if timing_metrics is None:
            raise ValueError(f"missing convergence timing metrics for seed {seed}")
        (
            observation_round,
            seconds,
            communication_bytes,
            communication_scalars,
            compute_entries,
            stable_observed,
        ) = (
            _convergence_time_sample(curve_metrics, timing_metrics, method_id)
        )
        round_samples.append(observation_round)
        time_samples.append(seconds)
        communication_byte_samples.append(communication_bytes)
        communication_scalar_samples.append(communication_scalars)
        compute_entry_samples.append(compute_entries)
        stable_observed_samples.append(stable_observed)
    times = np.asarray(time_samples, dtype=np.float64)
    rounds = np.asarray(round_samples, dtype=np.int64)
    mean = float(np.mean(times))
    std = float(np.std(times, ddof=1)) if times.size > 1 else 0.0
    return (
        mean,
        std,
        times,
        rounds,
        np.asarray(communication_byte_samples, dtype=np.int64),
        np.asarray(communication_scalar_samples, dtype=np.int64),
        np.asarray(compute_entry_samples, dtype=np.int64),
        np.asarray(stable_observed_samples, dtype=np.bool_),
    )


def _controlled_convergence_time_sample(
    curve_metrics: dict[str, Any],
    method_id: str,
) -> tuple[int, int, float, int, int, int, bool]:
    """Return a controlled method's observed stop/hit/censor checkpoint audit.

    These are method-local cumulative simulator times, not the original
    four-method truncated timing estimates. Baheri may record a method-native
    projective-residual stop; otherwise a no-hit trajectory is retained as a
    right-censored lower bound at the final checkpoint.
    """

    run = _run_by_method(curve_metrics, method_id)
    native_rounds, values = _trajectory_arrays(
        run,
        initial_objective=_common_initial_objective(curve_metrics),
    )
    display_rounds = _communication_rounds(run, native_rounds)
    if _uses_baheri_native_projective_stop(run):
        completed_rounds = int(dict(run.get("extra", {})).get("completed_rounds", -1))
        if completed_rounds != int(round(float(native_rounds[-1]))):
            raise ValueError(
                "Baheri--Vahid native stop must coincide with the final completed outer checkpoint"
            )
        stable_index = int(values.size - 1)
        stable_observed = True
    else:
        stable_index = _objective_convergence_index(values)
        stable_observed = stable_index is not None
    observation_index = int(values.size - 1 if stable_index is None else stable_index)
    trajectory = dict(run.get("trajectory", {}))

    def aligned_ints(field: str) -> np.ndarray:
        raw = trajectory.get(field)
        if not isinstance(raw, list) or len(raw) != values.size:
            raise ValueError(f"{method_id} requires checkpoint-aligned trajectory.{field}")
        parsed = np.asarray([int(value) for value in raw], dtype=np.int64)
        if np.any(parsed < 0) or np.any(np.diff(parsed) < 0):
            raise ValueError(f"{method_id} trajectory.{field} must be cumulative")
        return parsed

    raw_runtime = trajectory.get("cumulative_runtime_seconds")
    if not isinstance(raw_runtime, list) or len(raw_runtime) != values.size:
        raise ValueError(f"{method_id} requires checkpoint-aligned cumulative runtime")
    runtime = np.asarray([float(value) for value in raw_runtime], dtype=np.float64)
    if (
        not bool(np.all(np.isfinite(runtime)))
        or np.any(runtime < 0.0)
        or np.any(np.diff(runtime) < 0.0)
    ):
        raise ValueError(f"{method_id} cumulative runtime must be finite and monotone")
    communication_scalars = aligned_ints("cumulative_communication_scalars")
    compute_entries = aligned_ints("cumulative_compute_cost_entries")
    communication = dict(run.get("communication", {}))
    total_scalars = int(communication.get("communication_scalars", 0))
    total_bytes = int(communication.get("communication_bytes", 0))
    if total_scalars <= 0 or total_bytes <= 0 or total_bytes % total_scalars:
        raise ValueError(f"{method_id} communication byte/scalar audit is invalid")
    bytes_per_scalar = total_bytes // total_scalars
    return (
        int(round(float(native_rounds[observation_index]))),
        int(round(float(display_rounds[observation_index]))),
        float(runtime[observation_index]),
        int(communication_scalars[observation_index] * bytes_per_scalar),
        int(communication_scalars[observation_index]),
        int(compute_entries[observation_index]),
        stable_observed,
    )


def _aggregate_controlled_convergence_time(
    curve_payloads: list[dict[str, Any]],
    method_id: str,
) -> tuple[
    float,
    float,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    native_rounds: list[int] = []
    display_rounds: list[int] = []
    times: list[float] = []
    communication_bytes: list[int] = []
    communication_scalars: list[int] = []
    compute_entries: list[int] = []
    stable_observed: list[bool] = []
    for metrics in curve_payloads:
        sample = _controlled_convergence_time_sample(metrics, method_id)
        native_rounds.append(sample[0])
        display_rounds.append(sample[1])
        times.append(sample[2])
        communication_bytes.append(sample[3])
        communication_scalars.append(sample[4])
        compute_entries.append(sample[5])
        stable_observed.append(sample[6])
    time_array = np.asarray(times, dtype=np.float64)
    return (
        float(np.mean(time_array)),
        float(np.std(time_array, ddof=1)) if time_array.size > 1 else 0.0,
        time_array,
        np.asarray(display_rounds, dtype=np.int64),
        np.asarray(communication_bytes, dtype=np.int64),
        np.asarray(communication_scalars, dtype=np.int64),
        np.asarray(compute_entries, dtype=np.int64),
        np.asarray(stable_observed, dtype=np.bool_),
        np.asarray(native_rounds, dtype=np.int64),
    )


def _draw_convergence_time_axis(
    ax: Any,
    aggregated: dict[str, dict[str, Any]],
    method_ids: list[str] | tuple[str, ...] | None = None,
) -> None:
    # Geometry remains shared with Figure 7; algorithm colors and ordering match the left panel.
    resolved_method_ids = _resolve_method_ids(method_ids)
    unsupported = [method_id for method_id in resolved_method_ids if method_id not in RUNTIME_METHOD_LABELS]
    if unsupported:
        raise ValueError(f"methods lack controlled runtime evidence: {', '.join(unsupported)}")
    plot_items = [(method_id, aggregated[method_id]) for method_id in resolved_method_ids]
    labels = [RUNTIME_METHOD_LABELS[method_id] for method_id, _ in plot_items]
    values = np.asarray([float(item["convergence_time_mean"]) for _, item in plot_items], dtype=np.float64)
    right_censored = np.asarray(
        [
            not bool(np.all(np.asarray(item["stable_observed_samples"], dtype=np.bool_)))
            for _, item in plot_items
        ],
        dtype=np.bool_,
    )
    # A symmetric sample SD is not an uncertainty interval when any sample is
    # right-censored. Preserve the descriptive values in the JSON sidecar,
    # suppress invalid error bars, and mark the lower bound with an upward
    # arrow at the observed bar height.
    errors = np.asarray(
        [
            0.0 if censored else float(item["convergence_time_std"])
            for (_, item), censored in zip(plot_items, right_censored)
        ],
        dtype=np.float64,
    )
    has_controlled_timing = any(
        method_id in CONTROLLED_ADDED_METHOD_IDS for method_id in resolved_method_ids
    )
    bar_values = np.array(values, dtype=np.float64, copy=True)
    if has_controlled_timing:
        fixed_low, fixed_high = ORIGINAL_RUNTIME_AXIS_LIMITS
        fixed_span = float(fixed_high - fixed_low)
        censor_cap = fixed_high - 0.13 * fixed_span
        bar_values = np.where(
            np.logical_and(right_censored, bar_values > censor_cap),
            censor_cap,
            bar_values,
        )
    draw_figure7_style_bar_axis(
        ax,
        labels=labels,
        values=bar_values,
        errors=errors,
        ylabel="Estimated\nTime (s)",
        colors=[PLOTTABLE_METHOD_COLORS[method_id] for method_id, _ in plot_items],
        show_xlabels=False,
        hatches=[METHOD_HATCHES[method_id] for method_id, _ in plot_items],
        edgecolor="#374151",
        bar_linewidth=0.75,
    )
    ax.set_xlim(-0.86, float(len(labels)) - 0.66)
    if has_controlled_timing:
        ax.set_ylim(*ORIGINAL_RUNTIME_AXIS_LIMITS)
    # Keep the large rotated unit centered in the dedicated gap between panels.
    ax.yaxis.label.set_y(0.50)
    ax.yaxis.label.set_fontsize(RUNTIME_AXIS_LABEL_FONTSIZE)
    ax.yaxis.label.set_fontfamily(PAPER_FONT_FAMILY)
    ax.yaxis.set_label_coords(-0.30, 0.50)
    for tick in ax.get_yticklabels():
        tick.set_fontsize(RUNTIME_TICK_FONTSIZE)
        tick.set_fontfamily(PAPER_FONT_FAMILY)
    for patch in ax.patches:
        center = patch.get_x() + 0.5 * patch.get_width()
        patch.set_width(0.62)
        patch.set_x(center - 0.31)
    ours_value = float(aggregated[OURS_METHOD_ID]["convergence_time_mean"])
    time_values = {
        method_id: float(item["convergence_time_mean"])
        for method_id, item in plot_items
        if method_id in DEFAULT_METHOD_IDS
        and bool(np.all(np.asarray(item["stable_observed_samples"], dtype=np.bool_)))
    }
    if OURS_METHOD_ID not in time_values:
        raise ValueError("the proposed method must have an observed stable timing sample in every seed")
    best_baseline_id, best_baseline_value = _best_baseline(time_values)
    reduction_percent = _relative_reduction_percent(ours=ours_value, reference=best_baseline_value)
    minimum_value_spacing = 0.08 * float(np.max(values + errors))
    for tick_value, tick_label in zip(ax.get_yticks(), ax.get_yticklabels()):
        if abs(float(tick_value) - ours_value) < minimum_value_spacing:
            tick_label.set_visible(False)
    # Match the left-panel convergence-round treatment: show Ours as a red
    # axis-side value without adding a full-width horizontal guide.
    ax.text(
        -0.035,
        ours_value,
        f"{ours_value:.1f}",
        transform=ax.get_yaxis_transform(),
        ha="right",
        va="center",
        color=METHOD_COLORS[OURS_METHOD_ID],
        fontfamily=PAPER_FONT_FAMILY,
        fontsize=RUNTIME_METHOD_FONTSIZE,
        fontweight="semibold",
        clip_on=False,
        zorder=8,
    )
    ax.plot(
        [-0.012, 0.0],
        [ours_value, ours_value],
        transform=ax.get_yaxis_transform(),
        color=METHOD_COLORS[OURS_METHOD_ID],
        linewidth=1.1,
        clip_on=False,
        zorder=8,
    )
    ours_x = float(resolved_method_ids.index(OURS_METHOD_ID))
    baseline_x = float(resolved_method_ids.index(best_baseline_id))
    ax.grid(True, axis="y", color="#d8dde5", linewidth=0.8, alpha=0.72)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_color("#9ca3af")
    ax.spines["left"].set_linewidth(0.9)
    if ax.lines:
        ax.lines[-1].set_color("#9ca3af")
        ax.lines[-1].set_linewidth(0.9)
    y_low, y_high = ax.get_ylim()
    y_span = float(y_high - y_low)
    for index, censored in enumerate(right_censored.tolist()):
        if not censored:
            continue
        arrow_start = float(bar_values[index]) + 0.006 * y_span
        arrow_end = min(
            y_high - 0.020 * y_span,
            arrow_start + 0.075 * y_span,
        )
        method_id = plot_items[index][0]
        ax.annotate(
            "",
            xy=(float(index), arrow_end),
            xytext=(float(index), arrow_start),
            arrowprops={
                "arrowstyle": "-|>",
                "facecolor": PLOTTABLE_METHOD_COLORS[method_id],
                "edgecolor": "#374151",
                "linewidth": 0.85,
                "mutation_scale": 15.0,
                "shrinkA": 0.0,
                "shrinkB": 0.0,
            },
            clip_on=False,
            zorder=9,
        )
    _draw_split_comparison_indicator(
        ax,
        x=ours_x,
        reference_x=baseline_x,
        reference_value=best_baseline_value,
        ours_value=ours_value,
        label=f"Cost\n{abs(reduction_percent):.1f}%",
        fontsize=23.0,
        gap_fraction=0.285,
        direction="down",
    )


def _write_multiseed_summary(
    path: Path,
    *,
    metric_paths: list[Path],
    timing_metric_paths: list[Path],
    metric_payloads: list[dict[str, Any]],
    aggregated: dict[str, dict[str, Any]],
    curve_method_ids: tuple[str, ...],
    timing_method_ids: tuple[str, ...],
    show_objective_comparison: bool,
    provenance_root: dict[str, Any] | None = None,
    protocol_amendment: dict[str, Any] | None = None,
    baheri_inner_diagnostic_provenance: dict[str, Any] | None = None,
    rendered_artifacts: dict[str, dict[str, Any]] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "source_metrics": [str(path_item) for path_item in metric_paths],
        "convergence_timing_source_metrics": [str(path_item) for path_item in timing_metric_paths],
        "seeds": [_metrics_seed(metrics, fallback_index=index) for index, metrics in enumerate(metric_payloads)],
        "num_seeds": int(len(metric_payloads)),
        "band": "mean +/- one sample standard deviation across random seeds",
        "rendering_contract": {
            "curve_method_ids": list(curve_method_ids),
            "timing_method_ids": list(timing_method_ids),
            "method_colors": {
                method_id: PLOTTABLE_METHOD_COLORS[method_id] for method_id in curve_method_ids
            },
            "curve_markers": {
                method_id: PLOTTABLE_METHOD_MARKERS[method_id]
                for method_id in curve_method_ids
            },
            "curve_linestyles": {
                method_id: PLOTTABLE_METHOD_LINESTYLES[method_id] for method_id in curve_method_ids
            },
            "baheri_curve_drawstyle": (
                "straight segments between completed outer checkpoints at their "
                "cumulative communication Rounds; no inner values are fabricated"
            ),
            "runtime_bar_hatches": {
                method_id: METHOD_HATCHES[method_id] for method_id in timing_method_ids
            },
            "runtime_method_axis_labels": "omitted; colors, hatches, and the LaTeX-native legend identify methods",
            "legend_space": "rightmost reserved column inside the figure PDF",
            "setting_note": "1,024 agents; exponential graph",
            "uncertainty_visibility": (
                "exact sample standard deviations with alpha 0.30 fill and explicit true-value boundaries; "
                "the standard-deviation arrays are not widened"
            ),
            "ours_annotations": (
                "deep-carmine annotations with a Round-160 objective comparison restricted to "
                "Ours and the original three baselines, plus an endpoint-linked L-shaped "
                "convergence-time comparison; enlarged direction and percentage labels interrupt the stems"
                if show_objective_comparison
                else "objective comparison annotation explicitly suppressed by the render request"
            ),
            "objective_axis_limits": list(
                ORIGINAL_OBJECTIVE_AXIS_LIMITS
                if any(
                    method_id in CONTROLLED_ADDED_METHOD_IDS
                    for method_id in curve_method_ids
                )
                else []
            ),
            "runtime_axis_limits": list(
                ORIGINAL_RUNTIME_AXIS_LIMITS
                if any(
                    method_id in CONTROLLED_ADDED_METHOD_IDS
                    for method_id in timing_method_ids
                )
                else []
            ),
            "x_axis_label": "Round",
            "y_axis_label": "WB Objective",
            "y_axis_semantics": (
                "arithmetic mean over evaluation measures of exact EMD with "
                "squared-Euclidean ground cost, i.e. mean W2-squared"
            ),
        },
        "convergence_definition": {
            "metric": "stable_relative_gap_to_run_minimum",
            "relative_gap": PLOT_CONVERGENCE_RELATIVE_GAP,
            "stability_requirement": "all subsequent rounds remain within the neighborhood",
            "reference_horizon_rounds": 500,
            "grid": "completed native outer checkpoints",
            "scope": (
                "common external-objective criterion for every method except Baheri--Vahid; "
                "Baheri--Vahid uses its recorded projective log-scaling residual tolerance"
                if BAHERI_METHOD_ID in curve_method_ids
                else "common external-objective criterion for every displayed method"
            ),
            "baheri_curve_grid": (
                "actual shared-uniform Round 0 and completed outer checkpoints "
                "at their cumulative communication Rounds"
            ),
        },
        "timing_thread_environment": dict(EXPECTED_THREAD_ENVIRONMENT),
        "convergence_time_measurement": (
            "the original four methods use the controlled truncated timing run's seconds per completed "
            "round multiplied by the observed stable round (or the horizon when right-censored); "
            "Baheri--Vahid uses checkpoint-aligned cumulative simulator runtime at its native "
            "projective-residual stop, while A2DWB uses the external-objective stable checkpoint "
            "or censor horizon; no new timing rerun is used"
            if BAHERI_METHOD_ID in timing_method_ids
            else "the original four methods use the controlled truncated timing run's seconds per "
            "completed round multiplied by the observed stable round (or the horizon when "
            "right-censored); A2DWB uses its external-objective stable checkpoint or censor "
            "horizon with checkpoint-aligned simulator runtime; no new timing rerun is used"
        ),
        "convergence_time_comparison_scope": (
            "bars show method-local time-to-stability observations or horizon lower bounds; the two added "
            "controlled simulators do not share the original four-method truncated timing protocol, and "
            "this is not time to a common WB-objective target"
            if BAHERI_METHOD_ID in timing_method_ids
            else "bars show method-local time-to-stability observations or horizon lower bounds; "
            "the A2DWB controlled simulator does not share the original four-method truncated "
            "timing protocol, and this is not time to a common WB-objective target"
        ),
        "convergence_time_remaining_caveat": (
            "methods run sequentially in a fixed order within each seed process rather than a randomized or "
            "counterbalanced benchmark order; upward arrows identify bars containing right-censored seeds"
        ),
        "methods": {},
    }
    if provenance_root is not None:
        payload["provenance_root"] = dict(provenance_root)
    if BAHERI_METHOD_ID not in curve_method_ids:
        payload["convergence_definition"].pop("baheri_curve_grid", None)
        payload["rendering_contract"].pop("baheri_curve_drawstyle", None)
        if "provenance_root" in payload:
            payload["provenance_root"].pop(
                "baheri_projective_stop_replacements",
                None,
            )
    if protocol_amendment is not None:
        payload["protocol_amendment"] = protocol_amendment
    if baheri_inner_diagnostic_provenance is not None:
        payload["baheri_inner_diagnostic_provenance"] = (
            baheri_inner_diagnostic_provenance
        )
    if rendered_artifacts is not None:
        payload["rendered_artifacts"] = rendered_artifacts
    objective_at_display_round: dict[str, float] = {}
    for method_id, item in aggregated.items():
        if method_id == BAHERI_METHOD_ID:
            checkpoint_index = int(
                max(
                    0,
                    np.searchsorted(
                        item["rounds"],
                        DISPLAY_ROUND_LIMIT,
                        side="right",
                    )
                    - 1,
                )
            )
            objective_at_display_round[method_id] = float(item["mean"][checkpoint_index])
        else:
            objective_at_display_round[method_id] = float(
                np.interp(DISPLAY_ROUND_LIMIT, item["rounds"], item["mean"])
            )
    objective_comparison_values = {
        method_id: objective_at_display_round[method_id]
        for method_id in DEFAULT_METHOD_IDS
        if method_id in objective_at_display_round
    }
    if set(objective_comparison_values) != set(DEFAULT_METHOD_IDS):
        raise ValueError(
            "the Round-160 Performance comparison requires all original four methods"
        )
    best_objective_id, best_objective = _best_baseline(
        objective_comparison_values
    )
    convergence_times = {
        method_id: float(item["convergence_time_mean"])
        for method_id, item in aggregated.items()
        if method_id in timing_method_ids
    }
    comparison_times = {
        method_id: seconds
        for method_id, seconds in convergence_times.items()
        if method_id in DEFAULT_METHOD_IDS
        and bool(
            np.all(
                np.asarray(
                    aggregated[method_id]["stable_observed_samples"],
                    dtype=np.bool_,
                )
            )
        )
    }
    best_time_id, best_time = _best_baseline(comparison_times)
    objective_comparison: dict[str, Any] = {
        "round": DISPLAY_ROUND_LIMIT,
        "ours": objective_at_display_round[OURS_METHOD_ID],
        "best_baseline_method_id": best_objective_id,
        "best_baseline": best_objective,
        "comparison_eligible_method_ids": list(DEFAULT_METHOD_IDS),
        "excluded_controlled_method_ids": [
            method_id
            for method_id in CONTROLLED_ADDED_METHOD_IDS
            if method_id in objective_at_display_round
        ],
        "comparison_scope": (
            "Ours versus the best of the original three Figure 3 baselines at Round 160; "
            "the two added controlled methods are excluded"
        ),
        "relative_reduction_percent": (
            _relative_reduction_percent(
                ours=objective_at_display_round[OURS_METHOD_ID],
                reference=best_objective,
            )
            if show_objective_comparison
            else None
        ),
        "displayed": bool(show_objective_comparison),
    }
    if not show_objective_comparison:
        objective_comparison["interpretation"] = (
            "the CLI/render request explicitly suppressed the original-four Round-160 annotation"
        )
    payload["improvement_comparisons"] = {
        "wb_objective_at_display_round": objective_comparison,
        "estimated_convergence_time": {
            "ours_seconds": convergence_times[OURS_METHOD_ID],
            "best_baseline_method_id": best_time_id,
            "best_baseline_seconds": best_time,
            "relative_reduction_percent": _relative_reduction_percent(
                ours=convergence_times[OURS_METHOD_ID], reference=best_time
            ),
            "included_method_ids": list(timing_method_ids),
            "comparison_eligible_method_ids": list(comparison_times),
            "right_censor_arrows": True,
            "right_censor_text_labels": False,
        },
    }
    if any(method_id in CONTROLLED_ADDED_METHOD_IDS for method_id in curve_method_ids):
        payload["controlled_adaptation_scope"] = {
            "claim_tier": "controlled-baseline",
            "paper_exact_promotion_status": "blocked",
            "metric_name": "offline_network_mean_primal_exact_emd_mean_w2_squared",
            "objective": (
                "external exact-EMD mean W2-squared evaluation of the completed-outer "
                "offline arithmetic mean of node primal weights"
            ),
            "mathematical_definition": (
                "F(b_bar)=mean_j W2^2((fixed_support,b_bar),eval_measure_j), "
                "b_bar=mean_i softmax(z_i)"
            ),
            "ground_cost": "squared_euclidean",
            "aggregation_order": (
                "softmax_each_node_then_arithmetic_mean_at_completed_outer_checkpoint"
            ),
            "centralized_at_evaluation": True,
            "fed_back_into_algorithm": False,
            "baheri_paper_shared_candidate": "softmax(mean_i z_i)",
            "baheri_readout_difference_before_consensus": "nonzero_before_consensus",
            "baheri_paper_figure1_metric": (
                "log_inner_consensus_residual_not_wb_objective"
            ),
            "blocking_inputs": [
                "no author code or complete paper experiment configuration",
                "paper does not report this exact-EMD mean-W2-squared trajectory",
                "shared-uniform z=0 replaces Algorithm 1 paper-native z=s",
            ],
            "round_semantics": {
                BAHERI_METHOD_ID: (
                    "the event-triggered packet broadcast supplies inner step 1 and is charged "
                    "exactly once; each continuation gossip step advances the normalized "
                    "communication Round once. Round 0 is the actual shared-uniform "
                    "algorithm initialization. The curve records the exact external objective "
                    "only after each completed outer iteration, at its cumulative communication "
                    "Round. That value is held constant through intervening inner communication "
                    "Rounds and changes vertically at the next completed outer checkpoint; any "
                    "outer-to-outer increase or oscillation is preserved. No inner-gossip "
                    "objective, monotonicization, or post-stop padding is used"
                ),
                A2DWB_METHOD_ID: (
                    "one normalized full-network Round is a seeded random-permutation sweep "
                    "of all 1,024 node activations; round-zero cache communication is audited separately"
                ),
            },
            "comparability_limit": (
                "the original four retain their published Figure 3 Round coordinates; the two controlled "
                "adaptations are fixed-support entropic comparators and are included in the wall-clock panel "
                "as method-local observations/lower bounds, not as paper-exact or equal-protocol speed claims"
            ),
            "baheri_grid_separation": (
                "the manuscript curve evaluates the offline arithmetic-mean primal readout "
                "b_bar=mean_i softmax(z_i) only at the actual shared-uniform Round-0 state "
                "and completed outer checkpoints. Each checkpoint is placed at its audited "
                "cumulative communication Round and held constant until the next outer "
                "checkpoint, where the curve changes vertically. No inner-gossip objective "
                "or post-stop suffix is synthesized. The original paper's Figure 1 "
                "reports an inner-consensus residual, not WB objective"
            ),
        }
        if BAHERI_METHOD_ID not in curve_method_ids:
            payload["controlled_adaptation_scope"] = {
                "claim_tier": "controlled-baseline",
                "included_controlled_method_ids": [A2DWB_METHOD_ID],
                "ground_cost": "squared_euclidean",
                "objective": "external exact-EMD mean W2-squared evaluation",
                "comparability_limit": (
                    "A2DWB is a controlled fixed-support comparator and its runtime is a "
                    "method-local observation/lower bound, not an equal-protocol speed claim"
                ),
                "round_semantics": {
                    A2DWB_METHOD_ID: (
                        "one normalized full-network Round is a seeded random-permutation "
                        "sweep of all 1,024 node activations; round-zero cache communication "
                        "is audited separately"
                    )
                },
            }
    for method_id, item in aggregated.items():
        method_payload: dict[str, Any] = {
            "label": PLOTTABLE_METHOD_LABELS[method_id],
            "rounds": item["rounds"].astype(float).tolist(),
            "objective_mean": item["mean"].astype(float).tolist(),
            "objective_std": item["std"].astype(float).tolist(),
            "objective_samples": item["samples"].astype(float).tolist(),
        }
        if method_id not in timing_method_ids:
            method_payload["runtime_panel_status"] = "excluded_by_explicit_render_contract"
            payload["methods"][method_id] = method_payload
            continue
        stable_observed = np.asarray(item["stable_observed_samples"], dtype=np.bool_)
        observation_rounds = np.asarray(item["convergence_round_samples"], dtype=np.int64)
        stable_round_samples: list[int | None] = [
            int(round_value) if bool(observed) else None
            for round_value, observed in zip(observation_rounds, stable_observed)
        ]
        censor_bounds: list[int | None] = [
            None if bool(observed) else int(round_value)
            for round_value, observed in zip(observation_rounds, stable_observed)
        ]
        controlled_timing = method_id in CONTROLLED_ADDED_METHOD_IDS
        baheri_native_stop = (
            method_id == BAHERI_METHOD_ID
            and bool(np.all(stable_observed))
        )
        method_payload.update({
            "runtime_panel_status": (
                "included_with_method_native_observed_stop"
                if baheri_native_stop
                else "included_with_right_censor_disclosure"
            ),
            "convergence_round_samples": stable_round_samples,
            "checkpoint_observation_round_samples": observation_rounds.astype(int).tolist(),
            "checkpoint_observation_native_round_samples": item[
                "observation_native_round_samples"
            ].astype(int).tolist(),
            "stable_observed_samples": stable_observed.astype(bool).tolist(),
            "right_censored_samples": np.logical_not(stable_observed).astype(bool).tolist(),
            "right_censor_lower_bound_round_samples": censor_bounds,
            "num_stable_observed": int(np.count_nonzero(stable_observed)),
            "num_right_censored": int(stable_observed.size - np.count_nonzero(stable_observed)),
            "convergence_time_metric": (
                "method-native projective log-scaling residual tolerance at the completed outer checkpoint"
                if baheri_native_stop
                else "method-local checkpoint observation time; exact time-to-stability when observed "
                "and a horizon lower bound when right-censored"
            ),
            "convergence_time_source_field": (
                "trajectory.cumulative_runtime_seconds at the stable/censor checkpoint"
                if controlled_timing
                else "controlled convergence_timing runtime.total_seconds / completed_rounds * "
                "the stable/censor observation round"
            ),
            "convergence_time_scope_includes": (
                "method-local initialization, completed optimization/communication rounds through convergence, "
                "per-round objective evaluation, final-state extraction, and runner "
                "result-payload bookkeeping"
            ),
            "convergence_time_scope_excludes": (
                "shared data/support/graph setup, post-run final evaluation, serialization, and plotting"
            ),
            "convergence_time_mean_seconds": float(item["convergence_time_mean"]),
            "convergence_time_std_seconds": float(item["convergence_time_std"]),
            "convergence_time_samples_seconds": item["convergence_time_samples"].astype(float).tolist(),
            "checkpoint_observation_time_seconds": item[
                "convergence_time_samples"
            ].astype(float).tolist(),
            "timing_source": item["timing_source"],
            "timing_comparability": (
                "controlled method-local simulator observation; not the original four-method timing protocol"
                if controlled_timing
                else "original four-method controlled truncated timing estimate"
            ),
            "convergence_communication_bytes_mean": float(
                np.mean(item["convergence_communication_byte_samples"])
            ),
            "convergence_communication_bytes_std": float(
                np.std(item["convergence_communication_byte_samples"], ddof=1)
                if item["convergence_communication_byte_samples"].size > 1
                else 0.0
            ),
            "convergence_communication_bytes_samples": item[
                "convergence_communication_byte_samples"
            ].astype(int).tolist(),
            "convergence_communication_scalars_mean": float(
                np.mean(item["convergence_communication_scalar_samples"])
            ),
            "convergence_communication_scalars_std": float(
                np.std(item["convergence_communication_scalar_samples"], ddof=1)
                if item["convergence_communication_scalar_samples"].size > 1
                else 0.0
            ),
            "convergence_communication_scalars_samples": item[
                "convergence_communication_scalar_samples"
            ].astype(int).tolist(),
            "convergence_compute_cost_entries_mean": float(
                np.mean(item["convergence_compute_entry_samples"])
            ),
            "convergence_compute_cost_entries_std": float(
                np.std(item["convergence_compute_entry_samples"], ddof=1)
                if item["convergence_compute_entry_samples"].size > 1
                else 0.0
            ),
            "convergence_compute_cost_entries_samples": item[
                "convergence_compute_entry_samples"
            ].astype(int).tolist(),
        })
        payload["methods"][method_id] = method_payload
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _write_paper_figure_snippet(
    output_dir: Path,
    *,
    curve_method_ids: tuple[str, ...] = DEFAULT_METHOD_IDS,
    timing_method_ids: tuple[str, ...] = DEFAULT_METHOD_IDS,
    show_objective_comparison: bool = True,
) -> Path:
    """Write the paper wrapper with its clickable legend in the lower-right reserve."""

    path = output_dir / PAPER_TEX_FILENAME
    snippet = r"""% Requires \usepackage{graphicx,xcolor,tikz}; natbib and cleveref provide the live references.
% Safe with or without the legacy Figure 3 macro definitions.
\usetikzlibrary{calc,patterns}
\providecolor{BaselineRefGray}{HTML}{374151}
\providecolor{BaselineOursFigureColor}{HTML}{B23A48}
\providecolor{BaselineUribeFigureColor}{HTML}{0072B2}
\providecolor{BaselineDvureFigureColor}{HTML}{D55E00}
\providecolor{BaselineKroshninFigureColor}{HTML}{56B4E9}
\makeatletter
\@ifundefined{BaselineObjectiveBox}{\newsavebox{\BaselineObjectiveBox}}{}
\@ifundefined{BaselineObjectiveW}{\newlength{\BaselineObjectiveW}}{}
\@ifundefined{BaselineObjectiveH}{\newlength{\BaselineObjectiveH}}{}
\makeatother
\providecommand{\BaselineObjectiveLegendFont}{\large}
\providecommand{\BaselineLegendTriangle}[1]{}
\providecommand{\BaselineLegendSquare}[1]{}
\providecommand{\BaselineLegendDiamond}[1]{}
\providecommand{\BaselineLegendCircle}[1]{}
\providecommand{\BaselineObjectiveLegend}{}
\providecommand{\BaselineObjectiveLinkedFigure}[2][\linewidth]{}
% The PDF reserves the lower-right region for this LaTeX-native legend, so the
% \cref/\citet entries remain live hyperlinks instead of being rasterized.
% A 0.45em row gap keeps the four clickable annotation rectangles disjoint.
% Each key jointly identifies the curve (line/marker) and runtime bar (hatched swatch).
\renewcommand{\BaselineLegendTriangle}[1]{\begin{tikzpicture}[baseline=-0.45ex,x=1cm,y=1cm]\draw[#1,opacity=0.22,line width=5pt,line cap=round] (0,0)--(0.48,0);\draw[#1,line width=1.45pt] (0,0)--(0.48,0);\fill[#1] (0.24,0.105)--(0.125,-0.095)--(0.355,-0.095)--cycle;\filldraw[fill=#1,draw=BaselineRefGray,line width=0.35pt] (0.58,-0.105) rectangle (0.82,0.105);\path[pattern=north east lines,pattern color=white] (0.58,-0.105) rectangle (0.82,0.105);\end{tikzpicture}}
\renewcommand{\BaselineLegendSquare}[1]{\begin{tikzpicture}[baseline=-0.45ex,x=1cm,y=1cm]\draw[#1,opacity=0.22,line width=5pt,line cap=round] (0,0)--(0.48,0);\draw[#1,dashed,line width=1.45pt] (0,0)--(0.48,0);\fill[#1] (0.14,-0.10) rectangle (0.34,0.10);\filldraw[fill=#1,draw=BaselineRefGray,line width=0.35pt] (0.58,-0.105) rectangle (0.82,0.105);\path[pattern=north west lines,pattern color=white] (0.58,-0.105) rectangle (0.82,0.105);\end{tikzpicture}}
\renewcommand{\BaselineLegendDiamond}[1]{\begin{tikzpicture}[baseline=-0.45ex,x=1cm,y=1cm]\draw[#1,opacity=0.22,line width=5pt,line cap=round] (0,0)--(0.48,0);\draw[#1,dash dot,line width=1.45pt] (0,0)--(0.48,0);\fill[#1] (0.24,0.13)--(0.37,0)--(0.24,-0.13)--(0.11,0)--cycle;\filldraw[fill=#1,draw=BaselineRefGray,line width=0.35pt] (0.58,-0.105) rectangle (0.82,0.105);\path[pattern=crosshatch,pattern color=white] (0.58,-0.105) rectangle (0.82,0.105);\end{tikzpicture}}
\renewcommand{\BaselineLegendCircle}[1]{\begin{tikzpicture}[baseline=-0.45ex,x=1cm,y=1cm]\draw[#1,opacity=0.22,line width=5pt,line cap=round] (0,0)--(0.48,0);\draw[#1,dotted,line width=1.45pt] (0,0)--(0.48,0);\fill[#1] (0.24,0) circle[radius=0.105];\filldraw[fill=#1,draw=BaselineRefGray,line width=0.35pt] (0.58,-0.105) rectangle (0.82,0.105);\path[pattern=dots,pattern color=white] (0.58,-0.105) rectangle (0.82,0.105);\end{tikzpicture}}
\renewcommand{\BaselineObjectiveLegend}{%
  \begin{tabular}{@{}l@{\hspace{0.45em}}l@{}}
    \BaselineLegendTriangle{BaselineOursFigureColor} & \cref{alg:interpolation_then_gossip}\\\noalign{\vskip0.45em}
    \BaselineLegendSquare{BaselineUribeFigureColor} & \citet{8619160}\\\noalign{\vskip0.45em}
    \BaselineLegendDiamond{BaselineDvureFigureColor} & \citet{NEURIPS2018_161882dd}\\\noalign{\vskip0.45em}
    \BaselineLegendCircle{BaselineKroshninFigureColor} & \citet{pmlr-v97-kroshnin19a}
  \end{tabular}%
}
\renewcommand{\BaselineObjectiveLinkedFigure}[2][\linewidth]{%
  \sbox{\BaselineObjectiveBox}{\includegraphics[width=#1]{#2}}%
  \setlength{\BaselineObjectiveW}{\wd\BaselineObjectiveBox}%
  \setlength{\BaselineObjectiveH}{\ht\BaselineObjectiveBox}%
  \begin{tikzpicture}
    \node[anchor=south west, inner sep=0pt, outer sep=0pt] (BaselineImage) at (0,0)
      {\usebox{\BaselineObjectiveBox}};%
    \node[anchor=south west, inner sep=0pt, outer sep=0pt,
          text=BaselineRefGray, font=\BaselineObjectiveLegendFont]
      at ($(BaselineImage.south west)+(0.755\BaselineObjectiveW,0.245\BaselineObjectiveH)$)
      {\BaselineObjectiveLegend};%
  \end{tikzpicture}%
}

\begin{figure}[t]
  \centering
  \BaselineObjectiveLinkedFigure[0.91\linewidth]{Figures/decentralized_baseline_wb_objective_curves.pdf}
  \vspace{-0.5em}
  \caption{\textbf{WB objective convergence and estimated time to convergence for decentralized solvers.}
  Left: mean WB objective; shaded bands denote $\pm1$ sample standard deviation over five random seeds.
  Right: mean estimated cumulative wall-clock time to each method-specific stable relative-minimum-gap convergence round;
  error bars denote
  $\pm1$ sample standard deviation. Red arrows and percentages report the reduction from the best baseline to our method.
  Convergence is the first completed native checkpoint whose objective is within
  $0.1\%$ of the corresponding run minimum over the full 500-native-checkpoint trajectory and remains in that neighborhood
  for all subsequent completed native checkpoints. Times are estimated from each controlled timing run's measured seconds per round.
  Timings include method-local
  initialization, optimization and communication, and per-round objective evaluation, but exclude shared
  setup, serialization, and plotting.
  These bars compare time to each method's own relative-minimum-gap convergence round, not time to a common WB-objective target.
  All methods use 1,024 agents, the same truncated-Gaussian measures, exponential graph, worker count, and thread environment.}
  \label{fig:decentralized_baseline_wb_objective_curves}
\end{figure}
"""
    controlled_methods = [
        method_id for method_id in curve_method_ids if method_id in CONTROLLED_ADDED_METHOD_IDS
    ]
    if controlled_methods:
        if tuple(timing_method_ids) != tuple(curve_method_ids):
            raise ValueError("controlled-adaptation paper snippet requires matching curve/timing methods")
        color_lines = [
            r"\providecolor{BaselineKroshninFigureColor}{HTML}{56B4E9}"
        ]
        if BAHERI_METHOD_ID in controlled_methods:
            color_lines.append(
                r"\providecolor{BaselineBaheriFigureColor}{HTML}{009E73}"
            )
        if A2DWB_METHOD_ID in controlled_methods:
            color_lines.append(
                r"\providecolor{BaselineZhangFigureColor}{HTML}{7A5195}"
            )
        snippet = snippet.replace(
            r"\providecolor{BaselineKroshninFigureColor}{HTML}{56B4E9}",
            "\n".join(color_lines),
        )
        snippet = snippet.replace(
            r"\providecommand{\BaselineLegendCircle}[1]{}",
            "\n".join(
                [
                    r"\providecommand{\BaselineLegendCircle}[1]{}",
                    r"\providecommand{\BaselineLegendPlus}[1]{}",
                    r"\providecommand{\BaselineLegendCross}[1]{}",
                ]
            ),
        )
        controlled_macros = r"""
\renewcommand{\BaselineLegendPlus}[1]{\begin{tikzpicture}[baseline=-0.45ex,x=1cm,y=1cm]\draw[#1,dash pattern=on 4pt off 1.5pt on 1pt off 1.5pt,line width=1.45pt] (0,0)--(0.48,0);\draw[#1,line width=1.45pt] (0.24,-0.11)--(0.24,0.11);\draw[#1,line width=1.45pt] (0.13,0)--(0.35,0);\filldraw[fill=#1,draw=BaselineRefGray,line width=0.35pt] (0.58,-0.105) rectangle (0.82,0.105);\path[pattern=grid,pattern color=white] (0.58,-0.105) rectangle (0.82,0.105);\end{tikzpicture}}
\renewcommand{\BaselineLegendCross}[1]{\begin{tikzpicture}[baseline=-0.45ex,x=1cm,y=1cm]\draw[#1,dash pattern=on 1pt off 1.25pt,line width=1.45pt] (0,0)--(0.48,0);\draw[#1,line width=1.45pt] (0.14,-0.11)--(0.34,0.11);\draw[#1,line width=1.45pt] (0.14,0.11)--(0.34,-0.11);\filldraw[fill=#1,draw=BaselineRefGray,line width=0.35pt] (0.58,-0.105) rectangle (0.82,0.105);\path[pattern=horizontal lines,pattern color=white] (0.58,-0.105) rectangle (0.82,0.105);\end{tikzpicture}}
"""
        snippet = snippet.replace(
            r"\renewcommand{\BaselineObjectiveLegend}{%",
            controlled_macros + "\n" + r"\renewcommand{\BaselineObjectiveLegend}{%",
        )
        legend_rows = [
            r"    \BaselineLegendCircle{BaselineKroshninFigureColor} & \citet{pmlr-v97-kroshnin19a}"
        ]
        if BAHERI_METHOD_ID in controlled_methods:
            legend_rows[-1] += r"\\\noalign{\vskip0.22em}"
            legend_rows.append(
                r"    \BaselineLegendPlus{BaselineBaheriFigureColor} & "
                r"\citet{baheri2025geometry}"
            )
        if A2DWB_METHOD_ID in controlled_methods:
            legend_rows[-1] += r"\\\noalign{\vskip0.22em}"
            legend_rows.append(
                r"    \BaselineLegendCross{BaselineZhangFigureColor} & "
                r"\citet{zhang2023asynchronous}"
            )
        snippet = snippet.replace(
            r"\BaselineLegendCircle{BaselineKroshninFigureColor} & \citet{pmlr-v97-kroshnin19a}",
            "\n".join(legend_rows).lstrip(),
        )
        snippet = snippet.replace(
            r"\providecommand{\BaselineObjectiveLegendFont}{\large}",
            r"\providecommand{\BaselineObjectiveLegendFont}{\footnotesize}",
        )
        snippet = snippet.replace(
            "0.45em row gap keeps the four",
            f"0.22em row gap keeps the {len(curve_method_ids)}",
        )
        snippet = snippet.replace(r"\vskip0.45em", r"\vskip0.22em")
        snippet = snippet.replace(
            r"(0.755\BaselineObjectiveW,0.245\BaselineObjectiveH)",
            r"(0.755\BaselineObjectiveW,0.165\BaselineObjectiveH)",
        )
        controlled_comparison_caption = (
            "The red Performance annotation at Round~160 compares our method only with the "
            f"best of the original three Figure~3 baselines; the {len(controlled_methods)} "
            "added controlled method(s) "
            "are excluded. The red runtime annotation compares our method with the fastest "
            "baseline in the original four-method controlled timing panel."
            if show_objective_comparison
            else (
                "The Round~160 Performance annotation is explicitly suppressed. The red runtime "
                "annotation compares our method with the fastest baseline in the original "
                "four-method controlled timing panel."
            )
        )
        snippet = snippet.replace(
            "Red arrows and percentages report the reduction from the best baseline to our method.",
            controlled_comparison_caption,
        )
        snippet = snippet.replace(
            "Right: mean estimated cumulative wall-clock time to each method-specific stable relative-minimum-gap convergence round;\n"
            "  error bars denote\n"
            "  $\\pm1$ sample standard deviation.",
            "Right: mean method-local time at the stable checkpoint, or at the 500-checkpoint "
            "horizon when stability is right-censored. Error bars denote $\\pm1$ sample standard "
            "deviation only for fully observed methods; upward arrows mark bars containing censored seeds.",
        )
        snippet = snippet.replace(
            "Times are estimated from each controlled timing run's measured seconds per round.",
            (
                "The original four times use controlled seconds-per-round estimates; "
                f"the {len(controlled_methods)} added time(s) use checkpoint-aligned "
                "cumulative simulator runtime."
            ),
        )
        if BAHERI_METHOD_ID in controlled_methods:
            convergence_text = (
                "Except for Baheri--Vahid, convergence is the first completed native checkpoint "
                "whose objective is within $0.1\\%$ of the corresponding run minimum over the full "
                "500-native-checkpoint trajectory and remains in that neighborhood for all subsequent "
                "completed native checkpoints. Baheri--Vahid instead uses its recorded method-native "
                "projective log-scaling residual tolerance."
            )
        else:
            convergence_text = (
                "Convergence is the first completed native checkpoint whose objective is within "
                "$0.1\\%$ of the corresponding run minimum over the full 500-native-checkpoint "
                "trajectory and remains in that neighborhood for all subsequent completed native "
                "checkpoints."
            )
        snippet = snippet.replace(
            "Convergence is the first completed native checkpoint whose objective is within\n"
            "  $0.1\\%$ of the corresponding run minimum over the full 500-native-checkpoint trajectory and remains in that neighborhood\n"
            "  for all subsequent completed native checkpoints.",
            convergence_text,
        )
        snippet = snippet.replace(
            "These bars compare time to each method's own relative-minimum-gap convergence round, "
            "not time to a common WB-objective target.",
            (
                "For fully observed methods, the bars report time to each method's own "
                "relative-minimum-gap convergence round; censored bars instead report "
                "checkpoint-horizon lower bounds. They do not report time to a common "
                "WB-objective target."
            ),
        )
        if BAHERI_METHOD_ID not in controlled_methods:
            disclosure = (
                "A$^2$DWB is included as a controlled fixed-support comparator; one normalized "
                "Round is a seeded permutation sweep of 1,024 node activations. Its runtime bar uses "
                "checkpoint-aligned controlled-simulator time rather than the original four-method "
                "truncated timing protocol; an upward arrow marks right censoring. The added "
                "controlled method does not enter the Round~160 Performance percentage. "
            )
        else:
            disclosure = (
            "The Baheri--Vahid and A$^2$DWB curves are controlled fixed-support entropic comparators, "
            "not paper-exact reproductions or equal-protocol speed claims. Their vertical value is "
            "the external exact-EMD mean squared-$W_2$ cost on the evaluation measures. For "
            "Baheri--Vahid it evaluates the completed-outer offline candidate "
            "$\\bar b=N^{-1}\\sum_i\\operatorname{softmax}(z_i)$. This centralized readout "
            "is not fed back into the algorithm and differs before consensus from the paper "
            "shared candidate $\\operatorname{softmax}(N^{-1}\\sum_i z_i)$. The Baheri--Vahid "
            "curve starts from the actual shared-uniform algorithm state at Round~0 and records the "
            "external objective only after each completed outer iteration, placed at that "
            "checkpoint's cumulative communication Round. Each completed-outer value is held "
            "constant through intervening inner communication Rounds and changes vertically at "
            "the next outer checkpoint, preserving any outer-to-outer increase or oscillation; "
            "no inner-gossip objective is evaluated for the curve. "
            "Its method-native "
            "observed stop uses the projective "
            "log-scaling residual tolerance. Its paper's Figure~1 instead plots an inner-consensus "
            "residual, which is not a WB-objective convergence curve. "
            "For A$^2$DWB, one normalized full-network Round is a seeded permutation sweep of 1,024 "
            "node activations. The two added runtime bars use checkpoint-aligned controlled-simulator "
            "times rather than the original four-method truncated timing protocol. Upward arrows mark "
            "bars containing at least one 500-checkpoint right-censored seed, so these bars are not "
            "paper-exact or equal-protocol speed claims. "
            "Neither added controlled method enters the Round~160 Performance percentage. "
            )
        snippet = snippet.replace(
            "All methods use 1,024 agents, the same truncated-Gaussian measures, exponential graph, "
            "worker count, and thread environment.}",
            disclosure
            + "All methods use 1,024 agents, the same truncated-Gaussian measures, exponential graph, "
            "worker count, and thread environment.}",
        )
    if not show_objective_comparison and not controlled_methods:
        snippet = snippet.replace(
            "Red arrows and percentages report the reduction from the best baseline to our method.",
            "The red runtime annotation compares our method with the fastest controlled baseline.",
        )
    path.write_text(snippet, encoding="utf-8")
    return path


def save_figure(
    metrics_paths: list[Path],
    output_dir: Path,
    *,
    timing_metrics_paths: list[Path],
    baheri_inner_metrics_paths: list[Path] | None = None,
    summary_output: Path | None = None,
    expected_num_seeds: int | None = None,
    curve_method_ids: list[str] | tuple[str, ...] | None = None,
    timing_method_ids: list[str] | tuple[str, ...] | None = None,
    show_objective_comparison: bool = True,
    write_png: bool = True,
) -> Path:
    if not metrics_paths:
        raise ValueError("at least one metrics path is required")
    if not timing_metrics_paths:
        raise ValueError("exact convergence timing metrics are required")
    if len(timing_metrics_paths) != len(metrics_paths):
        raise ValueError("curve and convergence timing metric counts must match")
    if expected_num_seeds is not None and len(metrics_paths) != int(expected_num_seeds):
        raise ValueError(f"expected {int(expected_num_seeds)} seed metrics, got {len(metrics_paths)}")
    metric_payloads = [_load_metrics(path) for path in metrics_paths]
    timing_metric_payloads = [_load_metrics(path) for path in timing_metrics_paths]
    timing_by_seed = _payloads_by_seed(timing_metric_payloads, source="convergence timing metrics")
    curve_seeds = {
        _metrics_seed(metrics, fallback_index=index) for index, metrics in enumerate(metric_payloads)
    }
    if set(timing_by_seed) != curve_seeds:
        raise ValueError("curve and convergence timing seeds must match")
    for seed, metrics in timing_by_seed.items():
        _validate_convergence_timing_config(metrics, seed=seed)
    resolved_curve_method_ids = _resolve_method_ids(curve_method_ids)
    resolved_timing_method_ids = _resolve_method_ids(timing_method_ids)
    controlled_curves = tuple(
        method_id
        for method_id in resolved_curve_method_ids
        if method_id in CONTROLLED_ADDED_METHOD_IDS
    )
    render_provenance: dict[str, Any] | None = None
    protocol_amendment: dict[str, Any] | None = None
    baheri_inner_diagnostic_provenance: dict[str, Any] | None = None
    if controlled_curves:
        allowed_controlled_orders = {
            ALL_PLOTTABLE_METHOD_IDS,
            tuple(
                method_id
                for method_id in ALL_PLOTTABLE_METHOD_IDS
                if method_id != BAHERI_METHOD_ID
            ),
        }
        if resolved_curve_method_ids not in allowed_controlled_orders:
            raise ValueError(
                "controlled-adaptation rendering requires the audited method order"
            )
        if resolved_timing_method_ids != resolved_curve_method_ids:
            raise ValueError(
                "controlled-adaptation rendering requires matching curve/timing methods"
            )
        if len(metrics_paths) != 5:
            raise ValueError("controlled rendering requires exactly 5 seed metrics")
        if summary_output is None:
            raise ValueError("controlled rendering requires a summary output")
        protocol_amendment = _validate_protocol_amendment(metric_payloads)
        render_provenance = validate_merged_provenance(
            curve_metric_paths=metrics_paths,
            curve_payloads=metric_payloads,
            timing_metric_paths=timing_metrics_paths,
        )
        # ``--baheri-inner-metrics`` is retained as a deprecated compatibility
        # option.  Inner-consensus diagnostics are not WB iterates and therefore
        # cannot alter the objective curve, stopping decision, or resources.
        del baheri_inner_metrics_paths
    if OURS_METHOD_ID not in resolved_curve_method_ids:
        raise ValueError("the figure contract requires the proposed method in the objective panel")
    if OURS_METHOD_ID not in resolved_timing_method_ids:
        raise ValueError("the figure contract requires the proposed method in the timing panel")
    missing_timing_curves = [
        method_id for method_id in resolved_timing_method_ids if method_id not in resolved_curve_method_ids
    ]
    if missing_timing_curves:
        raise ValueError(
            f"timing methods must also be plotted as curves: {', '.join(missing_timing_curves)}"
        )
    first_metrics = metric_payloads[0]
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = output_dir / FIGURE_FILENAME
    pdf_path = figure_path.with_suffix(".pdf")

    runs = _ordered_decentralized_runs(first_metrics, resolved_curve_method_ids)
    colors = [PLOTTABLE_METHOD_COLORS[str(run["method_id"])] for run in runs]
    markers = [PLOTTABLE_METHOD_MARKERS[str(run["method_id"])] for run in runs]
    all_values: list[float] = []
    ours_marker: tuple[float, float] | None = None
    display_round_limit = DISPLAY_ROUND_LIMIT
    aggregated: dict[str, dict[str, Any]] = {}

    fig = plt.figure(figsize=(COMBINED_FIGURE_WIDTH, COMBINED_FIGURE_HEIGHT), dpi=600, facecolor="white")
    ax = fig.add_axes(
        (
            0.210 * CURVE_FIGURE_WIDTH / COMBINED_FIGURE_WIDTH,
            AXIS_BOTTOM,
            0.710 * CURVE_FIGURE_WIDTH / COMBINED_FIGURE_WIDTH,
            AXIS_HEIGHT,
        )
    )
    for index, run in enumerate(runs):
        method_id = str(run["method_id"])
        rounds, values, std, samples = _aggregate_method_trajectories(metric_payloads, method_id)
        aggregated[method_id] = {
            "rounds": rounds,
            "mean": values,
            "std": std,
            "samples": samples,
        }
        convergence_round_samples: np.ndarray | None = None
        if method_id in resolved_timing_method_ids:
            if method_id in CONTROLLED_ADDED_METHOD_IDS:
                (
                    convergence_time_mean,
                    convergence_time_std,
                    convergence_time_samples,
                    convergence_round_samples,
                    convergence_communication_byte_samples,
                    convergence_communication_scalar_samples,
                    convergence_compute_entry_samples,
                    stable_observed_samples,
                    observation_native_round_samples,
                ) = _aggregate_controlled_convergence_time(metric_payloads, method_id)
                timing_source = "controlled_checkpoint_cumulative_runtime_seconds"
            else:
                (
                    convergence_time_mean,
                    convergence_time_std,
                    convergence_time_samples,
                    convergence_round_samples,
                    convergence_communication_byte_samples,
                    convergence_communication_scalar_samples,
                    convergence_compute_entry_samples,
                    stable_observed_samples,
                ) = _aggregate_method_convergence_time(
                    metric_payloads,
                    timing_by_seed,
                    method_id,
                )
                observation_native_round_samples = np.array(
                    convergence_round_samples,
                    dtype=np.int64,
                    copy=True,
                )
                timing_source = "controlled_truncated_timing_linear_estimate"
            aggregated[method_id].update(
                {
                    "convergence_time_mean": convergence_time_mean,
                    "convergence_time_std": convergence_time_std,
                    "convergence_time_samples": convergence_time_samples,
                    "convergence_round_samples": convergence_round_samples,
                    "convergence_communication_byte_samples": convergence_communication_byte_samples,
                    "convergence_communication_scalar_samples": convergence_communication_scalar_samples,
                    "convergence_compute_entry_samples": convergence_compute_entry_samples,
                    "stable_observed_samples": stable_observed_samples,
                    "observation_native_round_samples": observation_native_round_samples,
                    "timing_source": timing_source,
                }
            )
        if method_id == OURS_METHOD_ID and convergence_round_samples is not None:
            marker_round = float(np.mean(convergence_round_samples))
            if float(rounds[0]) <= marker_round <= float(rounds[-1]):
                ours_marker = (marker_round, float(np.interp(marker_round, rounds, values)))
        visible = rounds <= display_round_limit
        lower = np.maximum(0.0, values - std)
        upper = values + std
        all_values.extend(lower[visible].astype(float).tolist())
        all_values.extend(upper[visible].astype(float).tolist())
        visible_count = int(np.count_nonzero(visible))
        marker_reference_count = visible_count if method_id == BAHERI_METHOD_ID else rounds.size
        marker_every = max(1, int(round(max(marker_reference_count, 1) / 8.0)))
        color = colors[index]
        marker = markers[index]
        plot_segments = _curve_plot_segments(run, rounds)
        step_kwargs: dict[str, str] = {}
        drawstyle = "default"
        for segment_index, point_indices in enumerate(plot_segments):
            segment_rounds = rounds[point_indices]
            segment_lower = lower[point_indices]
            segment_upper = upper[point_indices]
            segment_values = values[point_indices]
            ax.fill_between(
                segment_rounds,
                segment_lower,
                segment_upper,
                color=color,
                alpha=BAND_ALPHA,
                edgecolor=color,
                linewidth=0.90,
                zorder=1,
                **step_kwargs,
            )
            ax.plot(
                segment_rounds,
                segment_lower,
                color=color,
                linewidth=BAND_BOUNDARY_LINEWIDTH,
                alpha=BAND_BOUNDARY_ALPHA,
                zorder=1.8,
                drawstyle=drawstyle,
            )
            ax.plot(
                segment_rounds,
                segment_upper,
                color=color,
                linewidth=BAND_BOUNDARY_LINEWIDTH,
                alpha=BAND_BOUNDARY_ALPHA,
                zorder=1.8,
                drawstyle=drawstyle,
            )
            ax.plot(
                segment_rounds,
                segment_values,
                label=(
                    PLOTTABLE_METHOD_LABELS[str(run["method_id"])]
                    if segment_index == 0
                    else None
                ),
                color=color,
                linewidth=MEAN_CURVE_LINEWIDTH,
                linestyle=PLOTTABLE_METHOD_LINESTYLES[method_id],
                marker=marker,
                markersize=10.4,
                markevery=marker_every,
                markerfacecolor=color,
                markeredgecolor="#ffffff",
                markeredgewidth=0.65,
                alpha=0.98,
                zorder=3,
                solid_capstyle="round",
                drawstyle=drawstyle,
            )
    if controlled_curves:
        ax.set_ylim(*ORIGINAL_OBJECTIVE_AXIS_LIMITS)
    elif all_values:
        ax.set_ylim(*_padded_limits(all_values, minimum_floor=0.0))
    ax.set_xlim(left=0.0, right=display_round_limit)
    ax.margins(x=0.02)
    ax.set_xlabel(
        "Round",
        fontfamily=PAPER_FONT_FAMILY,
        fontsize=AXIS_LABEL_FONTSIZE,
        labelpad=3,
    )
    ax.set_ylabel("WB Objective", fontfamily=PAPER_FONT_FAMILY, fontsize=AXIS_LABEL_FONTSIZE, labelpad=2)
    _style_axis(ax)
    if ours_marker is not None:
        marker_round, marker_value = ours_marker
        y_low, _ = ax.get_ylim()
        ax.vlines(
            marker_round,
            y_low,
            marker_value,
            color=METHOD_COLORS[OURS_METHOD_ID],
            linewidth=1.45,
            linestyle=(0, (3.0, 2.0)),
            alpha=0.82,
            zorder=1,
        )
        x_low, x_high = ax.get_xlim()
        ticks = [
            float(tick)
            for tick in ax.get_xticks()
            if float(x_low) - 1.0e-9 <= float(tick) <= float(x_high) + 1.0e-9
        ]
        minimum_marker_spacing = 0.08 * float(display_round_limit)
        ticks = [tick for tick in ticks if abs(tick - marker_round) >= minimum_marker_spacing]
        ticks.append(float(marker_round))
        ticks = sorted(ticks)
        ax.set_xticks(ticks)
        labels = []
        for tick in ticks:
            if abs(tick - marker_round) <= 1.0e-6:
                labels.append(
                    f"{int(round(marker_round))}"
                    if abs(marker_round - round(marker_round)) < 1.0e-6
                    else f"{marker_round:.1f}"
                )
            else:
                labels.append(f"{int(round(tick))}" if abs(tick - round(tick)) < 1.0e-6 else f"{tick:g}")
        ax.set_xticklabels(labels)
        for tick, label in zip(ticks, ax.get_xticklabels()):
            label.set_fontfamily("STIXGeneral")
            label.set_fontsize(24.0)
            if abs(tick - marker_round) <= 1.0e-6:
                label.set_color(METHOD_COLORS[OURS_METHOD_ID])
                label.set_fontweight("semibold")

    objective_at_display_round = {
        method_id: float(
            np.interp(
                display_round_limit,
                aggregated[method_id]["rounds"],
                aggregated[method_id]["mean"],
            )
        )
        for method_id in DEFAULT_METHOD_IDS
    }
    if show_objective_comparison:
        _, best_objective = _best_baseline(objective_at_display_round)
        ours_objective = objective_at_display_round[OURS_METHOD_ID]
        objective_reduction = _relative_reduction_percent(ours=ours_objective, reference=best_objective)
        comparison_x = 0.700 * display_round_limit
        _draw_split_comparison_indicator(
            ax,
            x=comparison_x,
            reference_x=0.985 * display_round_limit,
            reference_value=best_objective,
            ours_value=ours_objective,
            label=f"Performance\n{abs(objective_reduction):.1f}%",
            fontsize=25.0,
            gap_fraction=0.360,
            show_reference_arrow=False,
            direction="up",
        )

    convergence_time_ax = fig.add_axes(
        (
            (CURVE_FIGURE_WIDTH + 0.27 * RUNTIME_FIGURE_WIDTH) / COMBINED_FIGURE_WIDTH,
            AXIS_BOTTOM,
            0.70 * RUNTIME_FIGURE_WIDTH / COMBINED_FIGURE_WIDTH,
            AXIS_HEIGHT,
        )
    )
    _draw_convergence_time_axis(convergence_time_ax, aggregated, resolved_timing_method_ids)

    # Align the shared experimental setting with the left panel Round label.
    fig.text(
        0.785,
        0.073,
        "1,024 agents; exponential graph",
        ha="center",
        va="center",
        color="#374151",
        fontfamily=PAPER_FONT_FAMILY,
        fontsize=SETTING_NOTE_FONTSIZE,
    )

    # Keep the intentional rightmost blank column for the clickable LaTeX legend.
    if write_png:
        fig.savefig(figure_path)
    fig.savefig(pdf_path)
    plt.close(fig)
    paper_tex_path = _write_paper_figure_snippet(
        output_dir,
        curve_method_ids=resolved_curve_method_ids,
        timing_method_ids=resolved_timing_method_ids,
        show_objective_comparison=show_objective_comparison,
    )
    if summary_output is not None:
        _write_multiseed_summary(
            summary_output,
            metric_paths=metrics_paths,
            timing_metric_paths=timing_metrics_paths,
            metric_payloads=metric_payloads,
            aggregated=aggregated,
            curve_method_ids=resolved_curve_method_ids,
            timing_method_ids=resolved_timing_method_ids,
            show_objective_comparison=show_objective_comparison,
            provenance_root=render_provenance,
            protocol_amendment=protocol_amendment,
            baheri_inner_diagnostic_provenance=(
                baheri_inner_diagnostic_provenance
            ),
            rendered_artifacts=(
                {
                    **(
                        {"figure_png": artifact_record(figure_path)}
                        if write_png
                        else {}
                    ),
                    "figure_pdf": artifact_record(pdf_path),
                    "figure_tex": artifact_record(paper_tex_path),
                }
                if render_provenance is not None
                else None
            ),
        )
    return figure_path if write_png else pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot decentralized baseline WB objective trajectories.")
    parser.add_argument(
        "--metrics",
        type=Path,
        action="append",
        default=None,
        help="Metrics JSON to plot. Pass multiple times to draw mean +/- std over seeds.",
    )
    parser.add_argument(
        "--timing-metrics",
        type=Path,
        action="append",
        required=True,
        help="Controlled truncated timing metrics used to estimate cumulative convergence time. Pass once per seed.",
    )
    parser.add_argument(
        "--baheri-inner-metrics",
        type=Path,
        action="append",
        default=None,
        help=(
            "Deprecated compatibility input. Baheri--Vahid inner-consensus "
            "diagnostics are ignored by the manuscript curve and resources."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--summary-output", type=Path, default=None)
    parser.add_argument(
        "--write-png",
        action="store_true",
        help="Also emit the optional PNG preview; the default delivery is PDF plus LaTeX.",
    )
    parser.add_argument(
        "--expected-num-seeds",
        type=int,
        default=None,
        help="Fail unless exactly this many seed metrics are supplied.",
    )
    parser.add_argument(
        "--curve-method-id",
        action="append",
        choices=ALL_PLOTTABLE_METHOD_IDS,
        default=None,
        help=(
            "Method to include in the objective panel. Repeat for an explicit order. "
            "Defaults to the original four methods."
        ),
    )
    parser.add_argument(
        "--timing-method-id",
        action="append",
        choices=ALL_PLOTTABLE_METHOD_IDS,
        default=None,
        help=(
            "Method to include in the controlled timing panel. Repeat for an explicit order. "
            "Defaults to the original four methods; six-curve rendering requires all six methods."
        ),
    )
    parser.add_argument(
        "--suppress-objective-comparison",
        action="store_true",
        help=(
            "Explicitly suppress the Round-160 Performance annotation. By default it compares "
            "Ours only with the original three Figure 3 baselines, even in the six-method figure."
        ),
    )
    args = parser.parse_args()

    metrics_paths = [_resolve(path) for path in (args.metrics or [DEFAULT_METRICS])]
    timing_metrics_paths = [_resolve(path) for path in args.timing_metrics]
    baheri_inner_metrics_paths = (
        [_resolve(path) for path in args.baheri_inner_metrics]
        if args.baheri_inner_metrics is not None
        else None
    )
    output_dir = _resolve(args.output_dir) if args.output_dir is not None else metrics_paths[0].parent
    summary_output = _resolve(args.summary_output) if args.summary_output is not None else None
    if summary_output is None and len(metrics_paths) > 1:
        summary_output = output_dir / "multiseed" / SUMMARY_FILENAME
    figure_path = save_figure(
        metrics_paths,
        output_dir,
        timing_metrics_paths=timing_metrics_paths,
        baheri_inner_metrics_paths=baheri_inner_metrics_paths,
        summary_output=summary_output,
        expected_num_seeds=args.expected_num_seeds,
        curve_method_ids=args.curve_method_id,
        timing_method_ids=args.timing_method_id,
        show_objective_comparison=not args.suppress_objective_comparison,
        write_png=args.write_png,
    )
    figure_pdf = (
        figure_path
        if figure_path.suffix.lower() == ".pdf"
        else figure_path.with_suffix(".pdf")
    )
    print(
        json.dumps(
            {
                "figure": str(figure_path),
                "figure_pdf": str(figure_pdf),
                "metrics": [str(path) for path in metrics_paths],
                "timing_metrics": [str(path) for path in timing_metrics_paths],
                "baheri_inner_metrics": (
                    [str(path) for path in baheri_inner_metrics_paths]
                    if baheri_inner_metrics_paths is not None
                    else None
                ),
                "summary": str(summary_output) if summary_output is not None else None,
                "paper_tex": str(output_dir / PAPER_TEX_FILENAME),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
