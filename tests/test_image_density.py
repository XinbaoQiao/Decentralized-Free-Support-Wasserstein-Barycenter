import numpy as np

from decentralized_wb.image_density import (
    build_image_density_dataset,
    darkness_density,
    generate_reference_image,
    sample_density_measure,
)


def test_darkness_density_is_normalized_and_prefers_dark_pixels():
    image = np.array(
        [
            [0.0, 1.0],
            [0.5, 0.75],
        ],
        dtype=np.float64,
    )

    density = darkness_density(image, density_floor=1e-6)

    assert density.shape == image.shape
    assert np.isclose(float(density.sum()), 1.0)
    assert density[0, 0] > density[1, 0] > density[1, 1] > density[0, 1]


def test_noisy_image_dataset_is_deterministic_and_clipped():
    first = build_image_density_dataset(num_nodes=3, image_size=24, seed=123, noise_type="mixed")
    second = build_image_density_dataset(num_nodes=3, image_size=24, seed=123, noise_type="mixed")

    assert first.clean_image.shape == (24, 24)
    assert np.allclose(first.clean_image, second.clean_image)
    assert np.allclose(first.noisy_images, second.noisy_images)
    assert np.allclose(first.densities, second.densities)
    assert np.all((0.0 <= first.noisy_images) & (first.noisy_images <= 1.0))
    assert np.allclose(first.densities.sum(axis=(1, 2)), np.ones(3))


def test_sample_density_measure_returns_image_coordinates_with_uniform_atoms():
    clean = generate_reference_image(20)
    density = darkness_density(clean)
    measure = sample_density_measure(density, sample_count=32, seed=42)

    assert measure.support.shape == (32, 2)
    assert np.all((0.0 <= measure.support) & (measure.support <= 1.0))
    assert np.allclose(measure.weights, np.full(32, 1.0 / 32))
