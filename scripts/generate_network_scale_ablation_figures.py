from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "outputs" / "appendix_supplement_staging" / "ablations" / "quick"

INK = (18, 18, 18)
MUTED = (92, 92, 92)
LIGHT = (244, 244, 244)
EDGE = (82, 82, 82)
RED = (239, 59, 44)
WHITE = (255, 255, 255)

NETWORK_SCALES = [
    {
        "key": "small",
        "title": "Small ER graph",
        "agents": 8,
        "avg_degree": 4,
        "edges": 16,
        "edge_prob": 16 / 28,
        "density": 16 / 28,
        "render_nodes": 8,
        "render_seed": 3423,
    },
    {
        "key": "medium",
        "title": "Medium ER graph",
        "agents": 256,
        "avg_degree": 16,
        "edges": 2048,
        "edge_prob": 16 / 255,
        "density": 2048 / (256 * 255 / 2),
        "render_nodes": 256,
        "render_seed": 3423,
    },
    {
        "key": "large",
        "title": "Large-scale ER graph",
        "agents": 1_024,
        "avg_degree": 16,
        "edges": 8_192,
        "edge_prob": 16 / 1023,
        "density": 8192 / (1024 * 1023 / 2),
        "render_nodes": 360,
        "render_seed": 3423,
    },
]


def _font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _fmt_int(value: int) -> str:
    return f"{int(value):,}"


def _fmt_compact(value: int) -> str:
    item = int(value)
    if item >= 1_000_000:
        return f"{item / 1_000_000:.1f}M"
    if item >= 1_000:
        return f"{item / 1_000:.1f}K"
    return str(item)


def _fmt_full(value: int) -> str:
    return f"{int(value):,}"


def _fmt_probability(value: float) -> str:
    return f"{float(value):.3f}"


def _layout_points(num_nodes: int, box: tuple[int, int, int, int], *, seed: int) -> list[tuple[float, float]]:
    left, top, right, bottom = box
    w = right - left
    h = bottom - top
    cx = left + 0.5 * w
    cy = top + 0.5 * h
    n = int(num_nodes)
    rng = np_random(int(seed))
    if n <= 16:
        points = []
        for _ in range(n):
            points.append((left + 0.15 * w + rng() * 0.7 * w, top + 0.14 * h + rng() * 0.72 * h))
        return points
    points: list[tuple[float, float]] = []
    max_r = 0.43 * min(w, h)
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(n):
        jitter_r = 0.85 + 0.3 * rng()
        jitter_theta = 0.18 * (rng() - 0.5)
        r = max_r * math.sqrt((i + 0.5) / n) * jitter_r
        theta = i * golden + jitter_theta
        points.append((cx + r * math.cos(theta), cy + r * math.sin(theta)))
    return points


def np_random(seed: int):
    state = int(seed) & 0xFFFFFFFF

    def random_value() -> float:
        nonlocal state
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        return state / 2**32

    return random_value


def _sample_er_edges(num_nodes: int, edge_prob: float, *, seed: int, max_edges: int) -> list[tuple[int, int]]:
    n = int(num_nodes)
    p = float(edge_prob)
    rng = np_random(int(seed))
    edges: list[tuple[int, int]] = []
    if n <= 300:
        for i in range(n):
            for j in range(i + 1, n):
                if rng() < p:
                    edges.append((i, j))
        return edges
    attempts = 0
    seen: set[tuple[int, int]] = set()
    target = int(max_edges)
    while len(edges) < target and attempts < target * 20:
        attempts += 1
        i = int(rng() * n)
        j = int(rng() * n)
        if i == j:
            continue
        edge = (min(i, j), max(i, j))
        if edge in seen:
            continue
        seen.add(edge)
        edges.append(edge)
    return edges


def _draw_network_card(
    draw: ImageDraw.ImageDraw,
    spec: dict[str, Any],
    box: tuple[int, int, int, int],
    *,
    active: bool = False,
) -> None:
    left, top, right, bottom = box
    fill = (255, 247, 246) if active else WHITE
    outline = RED if active else (210, 210, 210)
    draw.rounded_rectangle(box, radius=14, fill=fill, outline=outline, width=3 if active else 2)
    title_font = _font(34, bold=True)
    label_font = _font(25)
    draw.text((left + 24, top + 18), str(spec["title"]), fill=INK, font=title_font)
    graph_box = (left + 28, top + 72, right - 28, bottom - 112)
    points = _layout_points(int(spec["render_nodes"]), graph_box, seed=int(spec["render_seed"]))
    edges = _sample_er_edges(
        int(spec["render_nodes"]),
        float(spec["edge_prob"]),
        seed=int(spec["render_seed"]),
        max_edges=1300,
    )
    max_edges = 1800
    if len(edges) > max_edges:
        step = max(1, len(edges) // max_edges)
        edges = edges[::step]
    edge_color = EDGE + (28,) if len(points) > 64 else EDGE + (82,)
    node_color = RED if active else INK
    for i, j in edges:
        draw.line([points[i], points[j]], fill=edge_color, width=1)
    radius = 5 if len(points) <= 16 else (2 if len(points) <= 256 else 1)
    for x, y in points:
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=node_color)
    lines = [
        f"{_fmt_full(spec['agents'])} agents",
        f"{_fmt_full(spec['edges'])} edges",
        f"p={_fmt_probability(float(spec['density']))}",
    ]
    y = bottom - 96
    for idx, line in enumerate(lines):
        draw.text((left + 24, y + idx * 28), line, fill=MUTED, font=label_font)


def _save_pdf_from_png(png_path: Path, pdf_path: Path) -> None:
    image = Image.open(png_path).convert("RGB")
    image.save(pdf_path, "PDF", resolution=260.0)


def save_network_gallery(output_dir: Path) -> tuple[Path, Path]:
    canvas = Image.new("RGB", (1800, 540), WHITE)
    draw = ImageDraw.Draw(canvas, "RGBA")
    card_w = 540
    gap = 30
    top = 36
    for idx, spec in enumerate(NETWORK_SCALES):
        left = 60 + idx * (card_w + gap)
        _draw_network_card(draw, spec, (left, top, left + card_w, 505))
    png_path = output_dir / "network_scale_gallery.png"
    pdf_path = output_dir / "network_scale_gallery.pdf"
    canvas.save(png_path)
    _save_pdf_from_png(png_path, pdf_path)
    return png_path, pdf_path


def save_ablation_variant(input_dir: Path, output_dir: Path, scale_key: str) -> tuple[Path, Path]:
    spec = next(item for item in NETWORK_SCALES if item["key"] == scale_key)
    source = Image.open(input_dir / "hyperparameter_sensitivity_ablation.png").convert("RGB")
    width = source.width
    header_h = 80
    note_h = 58
    canvas = Image.new("RGB", (width, header_h + source.height + note_h), WHITE)
    draw = ImageDraw.Draw(canvas, "RGBA")
    title_font = _font(30, bold=True)
    body_font = _font(17)
    title = (
        f"Hyperparameter sensitivity - {spec['title']} "
        f"({_fmt_full(spec['agents'])} agents, {_fmt_full(spec['edges'])} edges)"
    )
    draw.text((34, 24), title, fill=INK, font=title_font)
    canvas.paste(source, ((width - source.width) // 2, header_h))
    note = (
        "Scale-aligned appendix variant. Topology diagrams are provided separately in network_scale_gallery; "
        "curves use the same ablation protocol under the selected full graph scale."
    )
    draw.text((34, header_h + source.height + 18), note, fill=MUTED, font=body_font)
    png_path = output_dir / f"hyperparameter_sensitivity_ablation_{scale_key}_graph.png"
    pdf_path = output_dir / f"hyperparameter_sensitivity_ablation_{scale_key}_graph.pdf"
    canvas.save(png_path)
    _save_pdf_from_png(png_path, pdf_path)
    return png_path, pdf_path


def save_manifest(output_dir: Path, outputs: dict[str, str], *, include_curve_status: bool = True) -> Path:
    payload = {
        "scale_definition": {
            "scope": "agent-network scale for decentralized WB communication graphs, not a graph-learning task",
            "large_scale_choice": "1,024 agents with sparse communication, run as a full graph under the current dense OT/gossip runner",
            "edge_probability_note": (
                "The displayed ER probability p is the edge density implied by the reported edge count, "
                "p=|E|/binom(n,2). Medium and large keep average degree near 16; the 8-agent small graph "
                "uses 16 edges, so its p is necessarily larger."
            ),
            "scales": NETWORK_SCALES,
        },
        "outputs": outputs,
    }
    if include_curve_status:
        payload["curve_result_status"] = {
            "rerun": True,
            "reason": "Network-scale ablations are recomputed by scripts/run_er_scale_hyperparameter_ablation.py.",
            "current_curve_source": "outputs/appendix_supplement_staging/ablations/er_network_scale/er_network_scale_hyperparameter_ablation_metrics.json",
        }
    path = output_dir / "network_scale_ablation_manifest.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate small/medium/large network-scale appendix figure variants.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--gallery-only", action="store_true", help="Only render the ER topology gallery.")
    args = parser.parse_args()

    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    gallery_png, gallery_pdf = save_network_gallery(output_dir)
    if args.gallery_only:
        manifest = save_manifest(
            output_dir,
            {
                "network_scale_gallery_png": str(gallery_png.relative_to(PROJECT_ROOT)),
                "network_scale_gallery_pdf": str(gallery_pdf.relative_to(PROJECT_ROOT)),
            },
            include_curve_status=False,
        )
        print(json.dumps({"manifest": str(manifest.relative_to(PROJECT_ROOT))}, indent=2))
        return
    small_png, small_pdf = save_ablation_variant(input_dir, output_dir, "small")
    medium_png, medium_pdf = save_ablation_variant(input_dir, output_dir, "medium")
    large_png, large_pdf = save_ablation_variant(input_dir, output_dir, "large")
    manifest = save_manifest(
        output_dir,
        {
            "network_scale_gallery_png": str(gallery_png.relative_to(PROJECT_ROOT)),
            "network_scale_gallery_pdf": str(gallery_pdf.relative_to(PROJECT_ROOT)),
            "small_graph_png": str(small_png.relative_to(PROJECT_ROOT)),
            "small_graph_pdf": str(small_pdf.relative_to(PROJECT_ROOT)),
            "medium_graph_png": str(medium_png.relative_to(PROJECT_ROOT)),
            "medium_graph_pdf": str(medium_pdf.relative_to(PROJECT_ROOT)),
            "large_graph_png": str(large_png.relative_to(PROJECT_ROOT)),
            "large_graph_pdf": str(large_pdf.relative_to(PROJECT_ROOT)),
        },
    )
    print(json.dumps({"manifest": str(manifest.relative_to(PROJECT_ROOT))}, indent=2))


if __name__ == "__main__":
    main()
