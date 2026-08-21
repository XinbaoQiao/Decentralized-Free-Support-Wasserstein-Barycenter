from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.transforms import Bbox

BLUE = "#1f45d8"
RED = "#ef2b1d"
BLACK = "#111111"


def load_and_crop_reference_cat(path, crop_out=None):
    img = Image.open(path).convert("L")
    arr = np.array(img)
    h, w = arr.shape
    quad = arr[: h // 2, w // 2 :]
    mask = quad < 220
    ys, xs = np.where(mask)
    x0 = max(0, xs.min() - 8)
    x1 = min(quad.shape[1], xs.max() + 8)
    y0 = max(0, ys.min() - 8)
    y1 = min(quad.shape[0], ys.max() + 8)
    crop = quad[y0:y1, x0:x1]
    if crop_out is not None:
        Image.fromarray(crop).save(crop_out)
    return crop


def load_reference_crop(path):
    return np.array(Image.open(path).convert("L"))


def dark_pixel_points_preserve_aspect(gray_crop, thresh=220):
    mask = gray_crop < thresh
    ys, xs = np.where(mask)
    H, W = gray_crop.shape
    scale = max(H - 1, W - 1)
    x = (xs - (W - 1) / 2) / scale + 0.5
    y = 0.5 - (ys - (H - 1) / 2) / scale
    return np.column_stack([x, y])

def farthest_point_sampling(points, m, seed=0):
    rng = np.random.default_rng(seed)
    n = len(points)
    if m >= n:
        return points.copy()
    idx = rng.integers(n)
    chosen = [idx]
    d2 = ((points - points[idx]) ** 2).sum(axis=1)
    for _ in range(m - 1):
        idx = int(np.argmax(d2))
        chosen.append(idx)
        d2 = np.minimum(d2, ((points - points[idx]) ** 2).sum(axis=1))
    return points[chosen]

def gaussian_grid_weights(points, grid_points, sigma=0.048):
    d2 = ((grid_points[:, None, :] - points[None, :, :]) ** 2).sum(axis=2)
    w = np.exp(-d2 / (2 * sigma**2)).sum(axis=1)
    w = w + 1e-12
    return w / w.sum()

def transform_display(points, x, y, w, h):
    pts = np.asarray(points)
    return np.column_stack([x + pts[:, 0] * w, y + pts[:, 1] * h])

def add_round_box(ax, x, y, w, h, edgecolor, lw=1.25):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.005,rounding_size=0.010",
        facecolor="none", edgecolor=edgecolor, linewidth=lw
    ))

def draw_grid(ax, x, y, w, h, cols, rows, color, size=10.5, alpha=1.0):
    xs = np.linspace(x + 0.045 * w, x + 0.955 * w, cols)
    ys = np.linspace(y + 0.11 * h, y + 0.89 * h, rows)
    X, Y = np.meshgrid(xs, ys)
    ax.scatter(X.ravel(), Y.ravel(), s=size, color=color, alpha=alpha, linewidths=0, zorder=1)
    return X, Y

def add_button(ax, x, y, w, h, text, color):
    add_round_box(ax, x, y, w, h, color, lw=1.1)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center",
        color=color, fontsize=13.8,
        fontweight="semibold", family="DejaVu Serif"
    )


def add_reference(ax, x, y, label, url=None, fontsize=8.4, fontweight="normal"):
    return ax.text(
        x, y, label,
        ha="center", va="center",
        color=BLUE, fontsize=fontsize,
        fontweight=fontweight, family="DejaVu Serif", url=url
    )


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent

out_dir = PROJECT_DIR / "outputs" / "fixed_vs_free_support_compact_final"
out_dir.mkdir(parents=True, exist_ok=True)
source_path = PROJECT_DIR / "assets" / "reference_cat_top_right_crop.png"
fallback_source_path = Path("reference_cat_source.png")
crop_path = out_dir / "reference_cat_top_right_crop.png"
fig_png = out_dir / "fixed_vs_free_support_compact_final.png"
fig_pdf = out_dir / "fixed_vs_free_support_compact_final.pdf"
fig_with_refs_png = out_dir / "fixed_vs_free_support_compact_final_with_refs.png"
fig_with_refs_pdf = out_dir / "fixed_vs_free_support_compact_final_with_refs.pdf"
fig_blank_refs_png = out_dir / "fixed_vs_free_support_compact_final_blank_refs.png"
fig_blank_refs_pdf = out_dir / "fixed_vs_free_support_compact_final_blank_refs.pdf"

if source_path.exists():
    gray_crop = load_reference_crop(source_path)
elif fallback_source_path.exists():
    gray_crop = load_and_crop_reference_cat(fallback_source_path, crop_out=crop_path)
else:
    raise FileNotFoundError(f"Missing reference image: {source_path}")

ref_points = dark_pixel_points_preserve_aspect(gray_crop, thresh=220)

N = 8
measures = [ref_points.copy() for _ in range(N)]

cols, rows = 15, 8
gx = np.linspace(0.045, 0.955, cols)
gy = np.linspace(0.11, 0.89, rows)
GX_unit, GY_unit = np.meshgrid(gx, gy)
grid_unit = np.column_stack([GX_unit.ravel(), GY_unit.ravel()])

fixed_weights = np.mean([gaussian_grid_weights(m, grid_unit, sigma=0.048) for m in measures], axis=0)
fixed_weights /= fixed_weights.sum()
free_support = farthest_point_sampling(ref_points, m=120, seed=1)

plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 14})

FIG_W, FIG_H = 10.25, 5.15
SOURCE_FIG_W = 14.2
SOURCE_FIG_H = 5.95
WIDTH_SCALE = SOURCE_FIG_W / FIG_W
HEIGHT_SCALE = SOURCE_FIG_H / FIG_H


def y_in(inches):
    return inches / FIG_H


def keep_height(value):
    return value * HEIGHT_SCALE


def keep_width(value):
    return value * WIDTH_SCALE


fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=220, facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

left_center_x, right_center_x = 0.3030, 0.75

left_box_w, box_h = keep_width(0.24), keep_height(0.175)
left_box_x = left_center_x - left_box_w / 2
left_top_y, left_bot_y = y_in(3.05), y_in(1.55)
right_init_x0, right_init_y0, right_init_w, right_init_h = (
    right_center_x - keep_width(0.285) / 2,
    y_in(3.37),
    keep_width(0.285),
    keep_height(0.135)
)
right_cat_x, right_cat_y, right_cat_w, right_cat_h = (
    right_center_x - keep_width(0.250) / 2,
    y_in(0.92),
    keep_width(0.250),
    keep_height(0.390)
)
title_y, subtitle_y = y_in(4.84), y_in(4.39)
divider_y0, divider_y1 = y_in(0.34), y_in(4.95)
button_y, button_h = y_in(0.34), keep_height(0.047)
left_button_w, right_button_w = keep_width(0.260), keep_width(0.290)
reference_x = left_center_x
reference_ys = [y_in(1.27), y_in(1.03), y_in(0.79)]

ax.text(left_center_x, title_y, "Fixed-Support", ha="center", va="center",
        color="white", fontsize=26.5, fontweight="bold",
        bbox={"boxstyle": "square,pad=0.08", "facecolor": BLUE, "edgecolor": BLUE})
ax.text(right_center_x, title_y, "Free-Support", ha="center", va="center",
        color="white", fontsize=26.5, fontweight="bold",
        bbox={"boxstyle": "square,pad=0.08", "facecolor": RED, "edgecolor": RED})
ax.text(left_center_x, subtitle_y, "Prescribed support grid", ha="center", va="center",
        color=BLUE, fontsize=15.7, fontweight="semibold")
ax.text(right_center_x, subtitle_y, "Arbitrary shared initialization",
        ha="center", va="center", color=RED, fontsize=14.5, fontweight="semibold")

ax.plot([0.5, 0.5], [divider_y0, divider_y1], color=BLACK, lw=1.35)

references = [
    ("Representative algorithms", None, 11.4, "semibold"),
    (
        "Dvurechensky et al. NeurIPS 2018",
        "https://papers.nips.cc/paper/8274-decentralize-and-randomize-faster-algorithm-for-wasserstein-barycenters",
        10.8,
        "normal",
    ),
    (
        "Kroshnin et al. ICML 2019",
        "https://proceedings.mlr.press/v97/kroshnin19a.html",
        10.8,
        "normal",
    ),
]
reference_artists = []
for ref_y, (label, url, fontsize, fontweight) in zip(reference_ys, references):
    reference_artists.append(
        add_reference(ax, reference_x, ref_y, label, url, fontsize=fontsize, fontweight=fontweight)
    )

add_round_box(ax, left_box_x, left_top_y, left_box_w, box_h, BLUE)
X_top, Y_top = draw_grid(ax, left_box_x, left_top_y, left_box_w, box_h, cols, rows, BLUE, size=10.3)

add_round_box(ax, left_box_x, left_bot_y, left_box_w, box_h, BLUE)
X_bot, Y_bot = draw_grid(ax, left_box_x, left_bot_y, left_box_w, box_h, cols, rows, BLUE, size=10.3, alpha=0.92)

grid_display = np.column_stack([X_bot.ravel(), Y_bot.ravel()])
p = fixed_weights / fixed_weights.max()
sizes = 4.0 + 285 * (p ** 1.58)
ax.scatter(grid_display[:, 0], grid_display[:, 1], s=sizes, color=BLUE, zorder=4)

rng = np.random.default_rng(13)
rx = rng.uniform(right_init_x0, right_init_x0 + right_init_w, 54)
ry = rng.uniform(right_init_y0, right_init_y0 + right_init_h, 54)
ax.scatter(rx, ry, s=16.5, color=RED, linewidths=0, zorder=2)

free_display = transform_display(free_support, right_cat_x, right_cat_y, right_cat_w, right_cat_h)
ax.scatter(free_display[:, 0], free_display[:, 1], s=16.5, color=RED, zorder=4)

add_button(
    ax, left_center_x - left_button_w / 2, button_y, left_button_w, button_h,
    "Optimizes weights on a fixed grid", BLUE
)
add_button(
    ax, right_center_x - right_button_w / 2, button_y, right_button_w, button_h,
    "Learns support from data geometry", RED
)

export_bbox = Bbox.from_bounds(0.95, 0, FIG_W - 0.95, FIG_H)


def save_outputs(png_path, pdf_path):
    fig.savefig(png_path, dpi=220, bbox_inches=export_bbox, pad_inches=0.008)
    fig.savefig(pdf_path, dpi=220, bbox_inches=export_bbox, pad_inches=0.008)


save_outputs(fig_png, fig_pdf)
save_outputs(fig_with_refs_png, fig_with_refs_pdf)

for artist in reference_artists:
    artist.set_visible(False)
save_outputs(fig_blank_refs_png, fig_blank_refs_pdf)
for artist in reference_artists:
    artist.set_visible(True)
plt.show()
