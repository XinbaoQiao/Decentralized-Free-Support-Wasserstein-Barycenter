from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import matplotlib.ticker as mticker
import numpy as np


FIGURE7_RED_PALETTE = ["#FCEEED", "#F3D9D8", "#F0CDC8", "#EFBEB8", "#F1B3AC", "#F09F97", "#B64342"]


def _compact_tick_label(label: str) -> str:
    return str(label).replace("Fully connected", "Fully conn.")


def _scientific_tick_label(value: float, _: int) -> str:
    if abs(float(value)) < 1e-15:
        return "0"
    return f"{float(value):.1e}".replace(".0e", "e").replace("e-0", "e-").replace("e+0", "e")


def draw_figure7_style_bar_axis(
    ax: Any,
    *,
    labels: Sequence[str],
    values: np.ndarray,
    errors: np.ndarray,
    ylabel: str,
    colors: Sequence[str] | None = None,
    show_xlabels: bool = True,
    hatches: Sequence[str] | None = None,
    edgecolor: str = "#ffffff",
    bar_linewidth: float = 0.8,
) -> None:
    """Draw the shared Figure 7 bar geometry, changing only data and y label."""

    values_array = np.asarray(values, dtype=np.float64)
    errors_array = np.asarray(errors, dtype=np.float64)
    if values_array.ndim != 1 or errors_array.shape != values_array.shape:
        raise ValueError("values and errors must be one-dimensional arrays with matching shapes")
    if len(labels) != int(values_array.size) or values_array.size == 0:
        raise ValueError("labels must be non-empty and match values")
    x_positions = np.arange(values_array.size, dtype=np.float64)
    if colors is None:
        bar_colors = (
            FIGURE7_RED_PALETTE
            + [FIGURE7_RED_PALETTE[-1]] * max(0, int(values_array.size) - len(FIGURE7_RED_PALETTE))
        )[: int(values_array.size)]
    else:
        bar_colors = [str(color) for color in colors]
        if len(bar_colors) != int(values_array.size):
            raise ValueError("colors must match values")
    if hatches is not None and len(hatches) != int(values_array.size):
        raise ValueError("hatches must match values")

    value_min = min(0.0, float(np.min(values_array - errors_array)))
    value_max = max(0.0, float(np.max(values_array + errors_array)))
    value_span = max(value_max - value_min, 1e-8)
    y_floor = value_min - 0.12 * value_span
    y_ceiling = value_max + 0.18 * value_span
    bars = ax.bar(
        x_positions,
        values_array,
        yerr=errors_array,
        width=0.74,
        color=bar_colors,
        edgecolor=str(edgecolor),
        linewidth=float(bar_linewidth),
        error_kw={"elinewidth": 0.95, "capthick": 0.95, "capsize": 3.5, "ecolor": "#272727"},
        zorder=3,
    )
    if hatches is not None:
        for patch, hatch in zip(bars.patches, hatches):
            patch.set_hatch(str(hatch))
    if show_xlabels:
        ax.set_xticks(x_positions, [_compact_tick_label(label) for label in labels])
    else:
        ax.set_xticks([])
    ax.set_xlim(-0.34, float(len(labels)) - 0.66)
    ax.set_ylim(y_floor, y_ceiling)
    ax.axhline(0.0, color="#272727", linewidth=1.05, zorder=2)
    ax.set_ylabel(str(ylabel), fontsize=11.8, labelpad=4)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=4))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_scientific_tick_label))
    ax.grid(False)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", which="major", length=0, colors="#272727", pad=2)
    ax.tick_params(axis="y", which="major", length=4.2, width=1.0, colors="#272727", pad=2)
    if show_xlabels:
        for tick in ax.get_xticklabels():
            tick.set_fontsize(10.5)
            tick.set_rotation(-90)
            tick.set_ha("center")
            tick.set_va("top")
    for tick in ax.get_yticklabels():
        tick.set_fontsize(10.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.25)
    ax.spines["bottom"].set_linewidth(1.25)
