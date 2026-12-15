"""Small mathematical regression tests for the standalone POD calculator."""

import numpy as np
import pytest

from sensorfoam import PODCalculator

from .samples import scalar_snapshots


def align_mode_signs(actual: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """Flip harmless SVD column signs before comparing equivalent modes."""
    signs = np.sign(np.sum(actual * expected, axis=0))
    signs[signs == 0] = 1.0
    return actual * signs[None, :]


def test_weighted_pod_matches_direct_svd_formula_and_is_weighted_orthonormal():
    snapshots = np.array(
        [[1.0, 2.0, 0.0], [3.0, 1.0, 2.0], [0.0, 4.0, 1.0], [2.0, 0.0, 5.0]]
    )
    result = scalar_snapshots(snapshots)
    pod = PODCalculator(number_of_modes=3, center=False, scale_fields=False).fit(result)

    weights = result["volume_weights"]
    sqrt_weights = np.sqrt(weights)
    expected_u, expected_sigma, _ = np.linalg.svd(
        snapshots * sqrt_weights[:, None], full_matrices=False
    )
    expected_modes = expected_u[:, :3] / sqrt_weights[:, None]

    np.testing.assert_allclose(pod["singular_values"], expected_sigma)
    np.testing.assert_allclose(
        align_mode_signs(pod["pod_modes"], expected_modes), expected_modes
    )
    gram = pod["pod_modes"].T @ (weights[:, None] * pod["pod_modes"])
    np.testing.assert_allclose(gram, np.eye(3), atol=1e-12)


@pytest.mark.parametrize(
    ("weights", "message"),
    [
        (np.ones(3), "shape"),
        (np.array([1.0, 2.0, 0.0, 4.0]), "strictly positive"),
        (np.array([1.0, 2.0, -3.0, 4.0]), "strictly positive"),
        (np.array([1.0, np.nan, 3.0, 4.0]), "finite"),
        (np.array([1.0, np.inf, 3.0, 4.0]), "finite"),
    ],
)
def test_invalid_volume_weights_are_rejected(weights, message):
    result = scalar_snapshots(np.ones((4, 3)))
    result["volume_weights"] = weights
    with pytest.raises(ValueError, match=message):
        PODCalculator(1).fit(result)


def test_centering_precedes_per_field_scaling():
    snapshots = np.array(
        [[10.0, 12.0, 14.0], [20.0, 24.0, 28.0], [1.0, 2.0, 3.0], [2.0, 4.0, 6.0]]
    )
    result = scalar_snapshots(snapshots)
    calculator = PODCalculator(2, center=True, scale_fields=True)
    calculator.fit(result)

    expected_mean = np.mean(snapshots, axis=1)
    np.testing.assert_allclose(calculator.mean_snapshot, expected_mean)
    centered = snapshots - expected_mean[:, None]
    np.testing.assert_allclose(np.mean(centered, axis=1), np.zeros(4))
    # The first and last centered columns tie for the largest weighted norm.
    scales = {"T": np.sqrt(2**2 + 2 * 4**2), "p": np.sqrt(1**2 + 2 * 2**2)}
    assert calculator.field_scales == pytest.approx(scales)
    for name, layout in result["field_layout"].items():
        rows = slice(layout["start"], layout["stop"])
        expected = centered[rows] / scales[name]
        np.testing.assert_allclose(calculator.processed_snapshots[rows], expected)


@pytest.mark.parametrize("option, value", [("center", "False"), ("scale_fields", 1)])
def test_options_require_booleans(option, value):
    with pytest.raises(ValueError, match=f"{option} must be a Boolean"):
        PODCalculator(2, **{option: value})
