from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHOD_ORDER = ("cooperative_dro", "dec_wbdro")
METHOD_LABELS = {
    "cooperative_dro": "Cooperative-DRO",
    "dec_wbdro": "Dec-WBDRO",
}
METHOD_STYLES: dict[str, dict[str, Any]] = {
    "cooperative_dro": {
        "color": "#2F5D8A",
        "linestyle": "-",
        "marker": "o",
    },
    "dec_wbdro": {
        "color": "#B23A48",
        "linestyle": "--",
        "marker": "s",
    },
}


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def render(raw_csv: Path, output_pdf: Path, output_png: Path | None = None) -> None:
    rows = _read_rows(raw_csv)
    seeds = sorted({int(row["seed"]) for row in rows})
    agents = sorted({int(row["agent"]) for row in rows})
    by_method: dict[str, np.ndarray] = {}
    for method in METHOD_ORDER:
        by_method[method] = np.asarray(
            [
                [
                    float(
                        next(
                            row["validation_loss"]
                            for row in rows
                            if row["method"] == method
                            and int(row["seed"]) == seed
                            and int(row["agent"]) == agent
                        )
                    )
                    for agent in agents
                ]
                for seed in seeds
            ]
        )

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
            "axes.labelsize": 11.5,
            "axes.titlesize": 12.0,
            "xtick.labelsize": 9.3,
            "ytick.labelsize": 9.3,
            "legend.fontsize": 10.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axis = plt.subplots(1, 1, figsize=(4.25, 3.0), dpi=220)
    handles = []
    for method in METHOD_ORDER:
        values = by_method[method]
        mean = values.mean(axis=0)
        sample_std = (
            values.std(axis=0, ddof=1)
            if values.shape[0] > 1
            else np.zeros(values.shape[1])
        )
        style = METHOD_STYLES[method]
        axis.fill_between(
            agents,
            mean - sample_std,
            mean + sample_std,
            color=style["color"],
            alpha=0.15,
            linewidth=0.0,
        )
        (handle,) = axis.plot(
            agents,
            mean,
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            linewidth=2.0,
            markersize=4.3,
            markerfacecolor="white",
            markeredgewidth=1.2,
            label=METHOD_LABELS[method],
        )
        handles.append(handle)

    axis.set_title("Node-local validation loss", fontweight="bold")
    axis.set_xlabel("Agent")
    axis.set_ylabel("Validation loss")
    axis.set_xticks(agents)
    axis.grid(True, color="#D8D8D8", linewidth=0.65, alpha=0.8)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_color("#555555")
        spine.set_linewidth(0.8)
    axis.tick_params(width=0.8, length=3.0)
    axis.legend(
        handles,
        [METHOD_LABELS[method] for method in METHOD_ORDER],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.16),
        frameon=False,
        ncol=2,
        handlelength=2.6,
        columnspacing=2.0,
        borderaxespad=0.0,
    )
    fig.subplots_adjust(left=0.155, right=0.98, bottom=0.205, top=0.73)

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "Title": "Node-local least-squares DRO validation",
        "Subject": f"Derived from {raw_csv.as_posix()}",
        "Creator": "decentralized-wasserstein-barycenter single-panel renderer",
    }
    fig.savefig(output_pdf, format="pdf", metadata=metadata)
    if output_png is not None:
        output_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_png, format="png", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render the WBDRO node-local validation plot as one panel."
    )
    parser.add_argument("--raw-csv", type=Path, required=True)
    parser.add_argument("--output-pdf", type=Path, required=True)
    parser.add_argument("--output-png", type=Path)
    args = parser.parse_args()
    render(args.raw_csv, args.output_pdf, args.output_png)


if __name__ == "__main__":
    main()
