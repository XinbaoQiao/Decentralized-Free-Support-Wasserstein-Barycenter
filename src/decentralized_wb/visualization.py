from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from decentralized_wb.distributions import DiscreteMeasure
from decentralized_wb.graph import build_graph_topology
from decentralized_wb.initialization import initialize_support
from decentralized_wb.metrics import estimated_consensus_barycenter_objective
from decentralized_wb.mixing import build_mixing_matrix
from decentralized_wb.runner import InterpolateThenGossipRunner


DEFAULT_SEED = 42
DEFAULT_IMAGE_EXTENT = (-1.6, 1.6, -1.6, 1.6)
SUPPORTED_SHAPES = ("crescent", "star", "ring-parts", "target-parts", "flower-parts", "point-cloud")


@dataclass(frozen=True)
class ShapeDataset:
    measures: list[DiscreteMeasure]
    sample_images: list[np.ndarray]


@dataclass(frozen=True)
class CachedRound:
    round_idx: int
    phase_eta: float
    before_local: np.ndarray
    after_local: np.ndarray
    after_gossip: np.ndarray
    consensus_support: np.ndarray
    post_gossip_consensus_residual: float
    estimated_consensus_objective: float


@dataclass(frozen=True)
class CachedSimulation:
    initial_supports: np.ndarray
    weights: np.ndarray
    adjacency: np.ndarray
    mixing_matrix: np.ndarray
    rounds: list[CachedRound]

    @property
    def post_gossip_residuals(self) -> np.ndarray:
        return np.asarray([item.post_gossip_consensus_residual for item in self.rounds], dtype=np.float64)

    @property
    def estimated_consensus_objectives(self) -> np.ndarray:
        return np.asarray([item.estimated_consensus_objective for item in self.rounds], dtype=np.float64)


def default_support_count(shape: str) -> int:
    normalized = _normalize_shape_name(shape)
    if normalized == "crescent":
        return 160
    if normalized in {"star", "ring-parts", "target-parts", "flower-parts"}:
        return 224
    if normalized == "point-cloud":
        return 128
    raise ValueError(_shape_error_message())


def default_splat_bandwidth(shape: str) -> float:
    normalized = _normalize_shape_name(shape)
    if normalized == "crescent":
        return 0.105
    if normalized == "star":
        return 0.085
    if normalized == "ring-parts":
        return 0.12
    if normalized == "target-parts":
        return 0.09
    if normalized == "flower-parts":
        return 0.09
    if normalized == "point-cloud":
        return 0.075
    raise ValueError(_shape_error_message())


def support_space_consensus_residual(supports: np.ndarray) -> float:
    values = np.asarray(supports, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError(f"supports must have shape [num_nodes, m, d], got {values.shape}")
    mean_support = values.mean(axis=0, keepdims=True)
    return float(np.mean(np.sum(np.square(values - mean_support), axis=(1, 2))))


def build_demo_adjacency(
    num_nodes: int,
    topology: str,
    *,
    seed: int = DEFAULT_SEED,
    grid_shape: tuple[int, int] | None = None,
    shortcut_count: int | None = None,
    geometric_radius: float | None = None,
) -> np.ndarray:
    topology_key = str(topology).lower().strip().replace("_", "-")
    if topology_key in {"fully-connected", "complete"}:
        return build_graph_topology(int(num_nodes), "fully_connected", seed=int(seed))
    if topology_key in {"ring", "grid", "star"}:
        return build_graph_topology(int(num_nodes), topology_key, grid_shape=grid_shape, seed=int(seed))
    if topology_key == "directed-ring":
        return _build_directed_ring(int(num_nodes))
    if topology_key == "exponential":
        return _build_exponential_graph(int(num_nodes))
    if topology_key == "ring-plus-shortcuts":
        return _build_ring_plus_shortcuts(int(num_nodes), seed=int(seed), shortcut_count=shortcut_count)
    if topology_key == "random-geometric":
        return _build_random_geometric(int(num_nodes), seed=int(seed), radius=geometric_radius)
    raise ValueError(
        "topology must be one of: fully-connected, ring, grid, star, directed-ring, exponential, "
        "ring-plus-shortcuts, random-geometric"
    )


def build_demo_mixing_matrix(adjacency: np.ndarray, topology: str) -> np.ndarray:
    topology_key = str(topology).lower().strip().replace("_", "-")
    graph = np.asarray(adjacency, dtype=np.float64)
    if topology_key == "directed-ring":
        n = int(graph.shape[0])
        if n == 1:
            return np.ones((1, 1), dtype=np.float64)
        mixing = 0.5 * np.eye(n, dtype=np.float64)
        for i in range(n):
            mixing[i, (i - 1) % n] = 0.5
        return mixing
    return build_mixing_matrix(graph, method="metropolis")


def _build_directed_ring(num_nodes: int) -> np.ndarray:
    n = int(num_nodes)
    adjacency = np.zeros((n, n), dtype=np.float64)
    if n <= 1:
        return adjacency
    for i in range(n):
        adjacency[(i + 1) % n, i] = 1.0
    return adjacency


def _build_exponential_graph(num_nodes: int) -> np.ndarray:
    n = int(num_nodes)
    adjacency = np.zeros((n, n), dtype=np.float64)
    if n <= 1:
        return adjacency
    offset = 1
    offsets: list[int] = []
    while offset < n:
        offsets.append(offset)
        offset *= 2
    for i in range(n):
        for step in offsets:
            j = (i + step) % n
            if i != j:
                adjacency[i, j] = 1.0
                adjacency[j, i] = 1.0
    np.fill_diagonal(adjacency, 0.0)
    return adjacency


def _build_ring_plus_shortcuts(
    num_nodes: int,
    *,
    seed: int,
    shortcut_count: int | None,
) -> np.ndarray:
    adjacency = build_graph_topology(int(num_nodes), "ring")
    n = int(num_nodes)
    if n < 4:
        return adjacency
    count = max(1, n // 4) if shortcut_count is None else max(0, int(shortcut_count))
    candidates = [(i, j) for i in range(n) for j in range(i + 1, n) if adjacency[i, j] == 0.0]
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(len(candidates))
    for idx in order[: min(count, len(candidates))]:
        i, j = candidates[int(idx)]
        adjacency[i, j] = 1.0
        adjacency[j, i] = 1.0
    return adjacency


def _build_random_geometric(
    num_nodes: int,
    *,
    seed: int,
    radius: float | None,
) -> np.ndarray:
    n = int(num_nodes)
    if n <= 0:
        raise ValueError("num_nodes must be positive")
    rng = np.random.default_rng(int(seed))
    points = rng.uniform(0.0, 1.0, size=(n, 2))
    threshold = 0.55 if radius is None else float(radius)
    if threshold <= 0.0:
        raise ValueError("geometric_radius must be positive")

    diffs = points[:, None, :] - points[None, :, :]
    distances = np.sqrt(np.sum(np.square(diffs), axis=-1))
    adjacency = (distances <= threshold).astype(np.float64)
    np.fill_diagonal(adjacency, 0.0)
    _connect_geometric_components(adjacency, distances)
    return adjacency


def _connect_geometric_components(adjacency: np.ndarray, distances: np.ndarray) -> None:
    while True:
        components = _connected_components(adjacency)
        if len(components) <= 1:
            return
        best_pair: tuple[int, int] | None = None
        best_distance = float("inf")
        anchor = components[0]
        rest = [node for component in components[1:] for node in component]
        for i in anchor:
            for j in rest:
                distance = float(distances[i, j])
                if distance < best_distance:
                    best_distance = distance
                    best_pair = (i, j)
        if best_pair is None:
            raise RuntimeError("failed to connect random geometric graph")
        i, j = best_pair
        adjacency[i, j] = 1.0
        adjacency[j, i] = 1.0


def _connected_components(adjacency: np.ndarray) -> list[list[int]]:
    n = int(adjacency.shape[0])
    unseen = set(range(n))
    components: list[list[int]] = []
    while unseen:
        start = unseen.pop()
        component = [start]
        stack = [start]
        while stack:
            node = stack.pop()
            for neighbor in np.flatnonzero(adjacency[node] > 0.0):
                item = int(neighbor)
                if item in unseen:
                    unseen.remove(item)
                    component.append(item)
                    stack.append(item)
        components.append(component)
    return components


def make_shape_dataset(
    *,
    shape: str,
    num_nodes: int,
    local_measure_size: int,
    seed: int = DEFAULT_SEED,
    image_size: int = 72,
    bandwidth: float | None = None,
) -> ShapeDataset:
    normalized = _normalize_shape_name(shape)
    if normalized not in SUPPORTED_SHAPES:
        raise ValueError(_shape_error_message())
    if int(num_nodes) <= 0:
        raise ValueError("num_nodes must be positive")
    if int(local_measure_size) <= 0:
        raise ValueError("local_measure_size must be positive")

    rng = np.random.default_rng(int(seed))
    measures: list[DiscreteMeasure] = []
    sample_images: list[np.ndarray] = []
    for node_id in range(int(num_nodes)):
        if normalized == "point-cloud":
            support = _sample_transformed_point_cloud(
                node_id=node_id,
                num_nodes=int(num_nodes),
                count=int(local_measure_size),
                rng=rng,
            )
        else:
            support = _sample_transformed_shape(
                normalized,
                node_id=node_id,
                num_nodes=int(num_nodes),
                count=int(local_measure_size),
                rng=rng,
            )
        weights = np.full((int(local_measure_size),), 1.0 / float(local_measure_size), dtype=np.float64)
        measures.append(DiscreteMeasure(support=support, weights=weights))
        sample_images.append(
            render_support_to_image(
                support,
                weights=weights,
                image_size=int(image_size),
                bandwidth=default_splat_bandwidth(normalized) if bandwidth is None else float(bandwidth),
            )
        )
    return ShapeDataset(measures=measures, sample_images=sample_images)


def _normalize_shape_name(shape: str) -> str:
    normalized = str(shape).lower().strip().replace("_", "-")
    if normalized == "pointcloud":
        return "point-cloud"
    if normalized in {"ringparts", "ring", "circle", "circle-parts"}:
        return "ring-parts"
    if normalized in {"target", "targetparts", "bullseye", "bullseye-parts"}:
        return "target-parts"
    if normalized in {"flower", "flowerparts"}:
        return "flower-parts"
    return normalized


def _shape_error_message() -> str:
    return "shape must be one of: " + ", ".join(repr(item) for item in SUPPORTED_SHAPES)


def _sample_transformed_shape(
    shape: str,
    *,
    node_id: int,
    num_nodes: int,
    count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    grid = np.linspace(-1.0, 1.0, 160, dtype=np.float64)
    xx, yy = np.meshgrid(grid, grid)
    phase = 2.0 * np.pi * float(node_id) / float(max(num_nodes, 1))
    warp = 0.035 * np.sin(phase)
    x_eval = xx
    y_eval = yy + warp * np.sin(2.0 * np.pi * xx)
    if shape == "crescent":
        density = _crescent_density(x_eval, y_eval, node_phase=phase)
    elif shape == "ring-parts":
        density = _ring_parts_density(x_eval, y_eval, node_phase=phase)
    elif shape == "target-parts":
        density = _target_parts_density(x_eval, y_eval, node_phase=phase)
    elif shape == "flower-parts":
        density = _flower_parts_density(x_eval, y_eval, node_phase=phase)
    else:
        density = _star_density(x_eval, y_eval, node_phase=phase)
    density = np.clip(density, 0.0, None).ravel()
    if float(density.sum()) <= 0.0:
        raise RuntimeError("shape density is empty")
    probabilities = density / float(density.sum())
    chosen = rng.choice(xx.size, size=int(count), replace=True, p=probabilities)
    points = np.column_stack([xx.ravel()[chosen], yy.ravel()[chosen]])

    angle = 0.16 * np.sin(phase)
    scale = 0.94 + 0.12 * (0.5 + 0.5 * np.cos(phase + 0.7))
    translation = 0.16 * np.array([np.cos(phase), np.sin(phase)], dtype=np.float64)
    transformed = _rotate(points * scale, angle) + translation
    transformed += rng.normal(loc=0.0, scale=0.018, size=transformed.shape)
    return np.clip(transformed, -1.35, 1.35).astype(np.float64, copy=False)


def _sample_transformed_point_cloud(
    *,
    node_id: int,
    num_nodes: int,
    count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    phase = 2.0 * np.pi * float(node_id) / float(max(num_nodes, 1))
    centers = np.array(
        [
            [-0.62, -0.35],
            [0.46, -0.28],
            [-0.06, 0.54],
        ],
        dtype=np.float64,
    )
    probs = np.array([0.36, 0.32, 0.32], dtype=np.float64)
    labels = rng.choice(centers.shape[0], size=int(count), replace=True, p=probs)
    base = centers[labels]
    anisotropic = rng.normal(size=(int(count), 2))
    anisotropic[:, 0] *= 0.13 + 0.02 * np.sin(phase)
    anisotropic[:, 1] *= 0.07 + 0.02 * np.cos(phase)
    points = base + anisotropic

    bend = 0.08 * np.sin(phase)
    points[:, 1] += bend * np.sin(2.7 * points[:, 0])
    angle = 0.35 * np.sin(phase + 0.3)
    scale = 0.92 + 0.16 * (0.5 + 0.5 * np.cos(phase))
    translation = 0.22 * np.array([np.cos(phase), np.sin(phase)], dtype=np.float64)
    transformed = _rotate(points * scale, angle) + translation
    transformed += rng.normal(loc=0.0, scale=0.012, size=transformed.shape)
    return np.clip(transformed, -1.35, 1.35).astype(np.float64, copy=False)


def _crescent_density(x: np.ndarray, y: np.ndarray, *, node_phase: float) -> np.ndarray:
    outer_radius = 0.72 + 0.025 * np.sin(node_phase)
    inner_radius = 0.58 + 0.025 * np.cos(node_phase)
    outer_center = np.array([-0.10 + 0.02 * np.cos(node_phase), 0.00], dtype=np.float64)
    inner_center = np.array([0.19 + 0.03 * np.sin(node_phase), 0.03 * np.cos(node_phase)], dtype=np.float64)
    outer_distance = np.sqrt(np.square(x - outer_center[0]) + np.square(y - outer_center[1]))
    inner_distance = np.sqrt(np.square(x - inner_center[0]) + np.square(y - inner_center[1]))
    outer = _smooth_indicator(outer_radius - outer_distance, softness=0.035)
    inner = _smooth_indicator(inner_radius - inner_distance, softness=0.035)
    return outer * (1.0 - inner)


def _star_density(x: np.ndarray, y: np.ndarray, *, node_phase: float) -> np.ndarray:
    theta = np.arctan2(y, x)
    radius = np.sqrt(np.square(x) + np.square(y))
    base = 0.52 + 0.02 * np.sin(node_phase)
    arm = 0.20 + 0.02 * np.cos(node_phase)
    boundary = base + arm * np.cos(5.0 * (theta + 0.08 * np.sin(node_phase)))
    return _smooth_indicator(boundary - radius, softness=0.03)


def _ring_parts_density(x: np.ndarray, y: np.ndarray, *, node_phase: float) -> np.ndarray:
    theta = np.arctan2(y, x)
    radius = np.sqrt(np.square(x) + np.square(y))
    ring_radius = 0.66 + 0.025 * np.sin(node_phase)
    thickness = 0.075 + 0.012 * np.cos(node_phase)
    ring = np.exp(-0.5 * np.square((radius - ring_radius) / thickness))
    gap_half_width = np.pi / 3.0
    gap_angle = _wrapped_angle(theta - node_phase)
    visible = _smooth_indicator(np.abs(gap_angle) - gap_half_width, softness=0.035)
    return ring * visible


def _target_parts_density(x: np.ndarray, y: np.ndarray, *, node_phase: float) -> np.ndarray:
    theta = np.arctan2(y, x)
    radius = np.sqrt(np.square(x) + np.square(y))
    outer = np.exp(-0.5 * np.square((radius - 0.72) / 0.055))
    inner = 0.82 * np.exp(-0.5 * np.square((radius - 0.39) / 0.045))
    center = 0.75 * np.exp(-0.5 * np.square(radius / 0.11))
    horizontal = np.exp(-0.5 * np.square(y / 0.035)) * _smooth_indicator(0.78 - np.abs(x), softness=0.035)
    vertical = np.exp(-0.5 * np.square(x / 0.035)) * _smooth_indicator(0.78 - np.abs(y), softness=0.035)
    cross = 0.22 * (horizontal + vertical)
    gap_width = 0.58
    gap = np.exp(-0.5 * np.square(_wrapped_angle(theta - node_phase) / gap_width))
    visible = 1.0 - 0.82 * gap
    return (outer + inner + center + cross) * np.clip(visible, 0.08, 1.0)


def _flower_parts_density(x: np.ndarray, y: np.ndarray, *, node_phase: float) -> np.ndarray:
    theta = np.arctan2(y, x)
    radius = np.sqrt(np.square(x) + np.square(y))
    petal_boundary = 0.45 + 0.20 * (0.5 + 0.5 * np.cos(6.0 * (theta + 0.06 * np.sin(node_phase))))
    silhouette = _smooth_indicator(petal_boundary - radius, softness=0.035)
    center = 0.65 * np.exp(-0.5 * np.square(radius / 0.18))
    rim = 0.22 * np.exp(-0.5 * np.square((radius - petal_boundary) / 0.05))
    gap_width = 0.62
    gap = np.exp(-0.5 * np.square(_wrapped_angle(theta - node_phase) / gap_width))
    visible = 1.0 - 0.72 * gap
    return (silhouette + center + rim) * np.clip(visible, 0.10, 1.0)


def _wrapped_angle(value: np.ndarray) -> np.ndarray:
    return (value + np.pi) % (2.0 * np.pi) - np.pi


def _smooth_indicator(value: np.ndarray, *, softness: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-value / float(softness)))


def _rotate(points: np.ndarray, angle: float) -> np.ndarray:
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    matrix = np.array([[c, -s], [s, c]], dtype=np.float64)
    return points @ matrix.T


def make_initial_support(seed: int, num_support: int, dimension: int = 2, scale: float = 0.45) -> np.ndarray:
    support = initialize_support(seed=int(seed), m=int(num_support), d=int(dimension), method="random")
    return np.clip(float(scale) * support, -1.15, 1.15)


def run_cached_interpolate_then_gossip(
    *,
    measures: list[DiscreteMeasure],
    adjacency: np.ndarray,
    num_support: int,
    seed: int = DEFAULT_SEED,
    rounds: int = 30,
    gossip_steps: int = 2,
    eta: float = 0.45,
    solver: str = "sinkhorn",
    sinkhorn_reg: float = 0.08,
    initial_support: np.ndarray | None = None,
    topology: str | None = None,
) -> CachedSimulation:
    if not measures:
        raise ValueError("measures must be non-empty")
    support = make_initial_support(seed=int(seed), num_support=int(num_support)) if initial_support is None else initial_support
    graph = np.asarray(adjacency, dtype=np.float64)
    topology_key = "directed-ring" if topology is not None and str(topology).lower().strip().replace("_", "-") == "directed-ring" else "undirected"
    mixing = build_demo_mixing_matrix(graph, topology_key)
    runner = InterpolateThenGossipRunner(
        measures=measures,
        initial_support=support,
        mixing_matrix=mixing,
        gossip_steps=int(gossip_steps),
        rounds=int(rounds),
        eta=float(eta),
        solver=str(solver),
        sinkhorn_reg=float(sinkhorn_reg),
    )

    initial_supports = np.array(runner.state.supports, dtype=np.float64, copy=True)
    cached_rounds: list[CachedRound] = []
    for _ in range(int(rounds)):
        result = runner.step()
        after_gossip = np.asarray(result.next_supports, dtype=np.float64)
        # This mean is meaningful because all nodes preserve ordered support identity.
        consensus_support = after_gossip.mean(axis=0)
        cached_rounds.append(
            CachedRound(
                round_idx=int(result.round_idx),
                phase_eta=float(result.eta),
                before_local=np.asarray(result.previous_supports, dtype=np.float64),
                after_local=np.asarray(result.interpolated_supports, dtype=np.float64),
                after_gossip=after_gossip,
                consensus_support=consensus_support,
                post_gossip_consensus_residual=support_space_consensus_residual(after_gossip),
                estimated_consensus_objective=estimated_consensus_barycenter_objective(
                    consensus_support,
                    runner.state.weights,
                    measures,
                    solver=str(solver),
                    sinkhorn_reg=float(sinkhorn_reg),
                ),
            )
        )
    return CachedSimulation(
        initial_supports=initial_supports,
        weights=np.array(runner.state.weights, dtype=np.float64, copy=True),
        adjacency=np.asarray(adjacency, dtype=np.float64),
        mixing_matrix=mixing,
        rounds=cached_rounds,
    )


def render_support_to_image(
    support: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    image_size: int = 72,
    bandwidth: float = 0.10,
    extent: tuple[float, float, float, float] = DEFAULT_IMAGE_EXTENT,
) -> np.ndarray:
    points = np.asarray(support, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"support must have shape [m, 2], got {points.shape}")
    if int(image_size) <= 0:
        raise ValueError("image_size must be positive")
    sigma = float(bandwidth)
    if sigma <= 0.0:
        raise ValueError("bandwidth must be positive")

    if weights is None:
        atom_weights = np.full((points.shape[0],), 1.0 / float(points.shape[0]), dtype=np.float64)
    else:
        atom_weights = np.asarray(weights, dtype=np.float64)
        if atom_weights.shape != (points.shape[0],):
            raise ValueError(f"weights must have shape [{points.shape[0]}], got {atom_weights.shape}")
        total = float(atom_weights.sum())
        if total <= 0.0:
            raise ValueError("weights must have positive total mass")
        atom_weights = atom_weights / total

    xmin, xmax, ymin, ymax = map(float, extent)
    xs = np.linspace(xmin, xmax, int(image_size), dtype=np.float64)
    ys = np.linspace(ymin, ymax, int(image_size), dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys)
    image = np.zeros((int(image_size), int(image_size)), dtype=np.float64)
    inv_two_sigma2 = 1.0 / (2.0 * sigma * sigma)
    for point, weight in zip(points, atom_weights, strict=True):
        dist2 = np.square(xx - point[0]) + np.square(yy - point[1])
        image += float(weight) * np.exp(-dist2 * inv_two_sigma2)
    max_value = float(image.max())
    if max_value > 0.0:
        image = image / max_value
    return np.clip(image, 0.0, 1.0)


def naive_pixel_average(
    measures: list[DiscreteMeasure],
    *,
    image_size: int,
    bandwidth: float,
    extent: tuple[float, float, float, float] = DEFAULT_IMAGE_EXTENT,
) -> np.ndarray:
    if not measures:
        raise ValueError("measures must be non-empty")
    images = [
        render_support_to_image(
            measure.support,
            weights=measure.weights,
            image_size=int(image_size),
            bandwidth=float(bandwidth),
            extent=extent,
        )
        for measure in measures
    ]
    image = np.mean(np.stack(images, axis=0), axis=0)
    max_value = float(image.max())
    return image / max_value if max_value > 0.0 else image
