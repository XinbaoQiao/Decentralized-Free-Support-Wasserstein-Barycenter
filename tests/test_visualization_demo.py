import numpy as np

import decentralized_wb.visualization as visualization_impl
from decentralized_wb.distributions import DiscreteMeasure
from decentralized_wb.mixing import check_mixing_matrix
from decentralized_wb.visualization import (
    build_demo_adjacency,
    build_demo_mixing_matrix,
    default_support_count,
    make_shape_dataset,
    render_support_to_image,
    run_cached_interpolate_then_gossip,
    support_space_consensus_residual,
)


def _small_measures() -> list[DiscreteMeasure]:
    centers = [
        np.array([-0.4, 0.0]),
        np.array([0.4, 0.0]),
        np.array([0.0, 0.4]),
        np.array([0.0, -0.4]),
    ]
    measures: list[DiscreteMeasure] = []
    for center in centers:
        support = center + np.array(
            [
                [-0.2, -0.1],
                [0.2, -0.1],
                [0.0, 0.2],
            ],
            dtype=np.float64,
        )
        measures.append(DiscreteMeasure(support=support, weights=np.full(3, 1.0 / 3.0)))
    return measures


def test_default_support_counts_match_demo_shapes():
    assert default_support_count("crescent") == 160
    assert default_support_count("star") == 224
    assert default_support_count("ring-parts") == 224
    assert default_support_count("target-parts") == 224
    assert default_support_count("flower-parts") == 224
    assert default_support_count("point-cloud") == 128


def test_point_cloud_dataset_has_node_specific_local_data_thumbnails():
    dataset = make_shape_dataset(
        shape="point-cloud",
        num_nodes=4,
        local_measure_size=64,
        seed=42,
        image_size=32,
        bandwidth=0.09,
    )

    assert len(dataset.measures) == 4
    assert len(dataset.sample_images) == 4
    assert dataset.measures[0].support.shape == (64, 2)
    assert dataset.sample_images[0].shape == (32, 32)
    assert not np.allclose(dataset.measures[0].support.mean(axis=0), dataset.measures[1].support.mean(axis=0))
    assert not np.allclose(dataset.sample_images[0], dataset.sample_images[1])


def test_ring_parts_dataset_uses_different_occluded_ring_views():
    dataset = make_shape_dataset(
        shape="ring-parts",
        num_nodes=4,
        local_measure_size=96,
        seed=42,
        image_size=40,
        bandwidth=0.08,
    )

    assert len(dataset.measures) == 4
    assert dataset.measures[0].support.shape == (96, 2)
    assert dataset.sample_images[0].shape == (40, 40)
    assert not np.allclose(dataset.sample_images[0], dataset.sample_images[1])


def test_ring_parts_density_removes_one_third_arc():
    angles = np.linspace(-np.pi, np.pi, 721, dtype=np.float64)
    radius = 0.66
    x = radius * np.cos(angles)
    y = radius * np.sin(angles)

    density = visualization_impl._ring_parts_density(x, y, node_phase=0.0)
    missing_sector = np.abs(angles) < 0.85 * np.pi / 3.0
    opposite_sector = np.abs(np.abs(angles) - np.pi) < 0.85 * np.pi / 3.0

    assert float(density[missing_sector].mean()) < 0.08 * float(density[opposite_sector].mean())


def test_richer_part_datasets_have_node_specific_views():
    for shape in ["target-parts", "flower-parts"]:
        dataset = make_shape_dataset(
            shape=shape,
            num_nodes=4,
            local_measure_size=96,
            seed=42,
            image_size=40,
            bandwidth=0.10,
        )

        assert len(dataset.measures) == 4
        assert dataset.measures[0].support.shape == (96, 2)
        assert dataset.sample_images[0].shape == (40, 40)
        assert not np.allclose(dataset.sample_images[0], dataset.sample_images[1])


def test_standard_demo_topologies_have_expected_shapes_and_mixing():
    for topology in ["fully-connected", "ring", "grid", "star", "exponential", "random-geometric"]:
        adjacency = build_demo_adjacency(9, topology, seed=42, grid_shape=(3, 3))
        mixing = build_demo_mixing_matrix(adjacency, topology)

        assert adjacency.shape == (9, 9)
        assert np.all(np.diag(adjacency) == 0.0)
        assert np.allclose(adjacency, adjacency.T)
        assert np.allclose(mixing.sum(axis=1), np.ones(9))
        assert np.allclose(mixing.sum(axis=0), np.ones(9))


def test_directed_ring_is_optional_not_part_of_undirected_topology_set():
    directed = build_demo_adjacency(6, "directed-ring", seed=42)
    assert not np.allclose(directed, directed.T)
    directed_mixing = build_demo_mixing_matrix(directed, "directed-ring")
    diagnostics = check_mixing_matrix(directed_mixing)
    assert diagnostics["is_row_stochastic"]
    assert diagnostics["is_column_stochastic"]
    assert not diagnostics["is_symmetric"]


def test_support_space_consensus_residual_matches_frobenius_formula():
    supports = np.array(
        [
            [[0.0, 0.0], [1.0, 1.0]],
            [[2.0, 0.0], [3.0, 1.0]],
        ],
        dtype=np.float64,
    )
    mean_support = supports.mean(axis=0)
    expected = np.mean(np.sum(np.square(supports - mean_support), axis=(1, 2)))

    assert support_space_consensus_residual(supports) == expected


def test_cached_simulation_records_two_phase_states_and_index_aligned_consensus():
    cache = run_cached_interpolate_then_gossip(
        measures=_small_measures(),
        adjacency=build_demo_adjacency(4, "ring-plus-shortcuts", seed=42, shortcut_count=1),
        num_support=3,
        seed=42,
        rounds=2,
        gossip_steps=1,
        eta=0.5,
        solver="emd",
    )

    assert len(cache.rounds) == 2
    first = cache.rounds[0]
    assert first.before_local.shape == (4, 3, 2)
    assert first.after_local.shape == (4, 3, 2)
    assert first.after_gossip.shape == (4, 3, 2)
    assert np.allclose(first.consensus_support, first.after_gossip.mean(axis=0))
    assert first.post_gossip_consensus_residual == support_space_consensus_residual(first.after_gossip)
    assert np.isfinite(cache.post_gossip_residuals).all()


def test_cached_simulation_records_consensus_barycenter_objective():
    cache = run_cached_interpolate_then_gossip(
        measures=_small_measures(),
        adjacency=build_demo_adjacency(4, "ring", seed=42),
        num_support=3,
        seed=42,
        rounds=2,
        gossip_steps=1,
        eta=0.5,
        solver="emd",
    )

    objectives = cache.estimated_consensus_objectives
    assert objectives.shape == (2,)
    assert np.isfinite(objectives).all()
    assert objectives[0] == cache.rounds[0].estimated_consensus_objective
    assert objectives[-1] == cache.rounds[-1].estimated_consensus_objective


def test_gaussian_splatting_renders_support_as_smooth_image():
    support = np.array(
        [
            [-0.4, -0.4],
            [0.4, -0.4],
            [0.0, 0.4],
        ],
        dtype=np.float64,
    )
    image = render_support_to_image(support, image_size=48, bandwidth=0.12)

    assert image.shape == (48, 48)
    assert np.isfinite(image).all()
    assert 0.0 <= image.min() <= image.max() <= 1.0
    assert np.count_nonzero(image > 0.05) > support.shape[0]
