"""DGEIM selects points on POD modes and interpolates new measurements."""

import numpy as np
import pytest

from sensorfoam import DGEIM, SnapshotMatrixBuilder

from .samples import scalar_snapshots


@pytest.fixture
def training():
    """Three fields with two cells each, observed at four times."""
    return scalar_snapshots([
        [2, 0, 1, 3],
        [1, 4, 0, 2],
        [0, 1, 3, 1],
        [3, 2, 1, 0],
        [4, 1, 2, 0],
        [1, 3, 2, 4],
    ], fields=["T", "p", "speed"])


def test_first_observable_wins_a_tie(training):
    # At the first step all normalized scores are one. Speed comes first in
    # the observable list but occupies the last two rows of the full state.
    model = DGEIM(1, ["speed", "T"], center=False, scale_fields=False)
    model.fit(training)
    assert model.sensor_field_paths == ["speed"]
    assert model.sensor_global_rows[0] in (4, 5)
    assert model.sensor_coordinates.shape == (1, 3)


def test_active_mask_excludes_largest_cell():
    train = scalar_snapshots([[10, 0], [2, 0]], fields=["T"])
    train["region_masks"][None][0] = False
    model = DGEIM(1, ["T"], center=False, scale_fields=False)
    model.fit(train)
    assert model.sensor_local_indices[0] == 1


def test_second_sensor_uses_the_next_mode_residual(training):
    model = DGEIM(2, ["T"], center=False, scale_fields=False)
    model.fit(training)
    rows = model.sensor_global_rows
    first, second = model.pod_modes.T
    residual = second - first * (second[rows[0]] / first[rows[0]])
    assert rows[1] == np.argmax(np.abs(residual[:2]))
    assert rows[0] != rows[1]
    np.testing.assert_allclose(model.interpolation_matrix, model.pod_modes[rows])
    assert np.linalg.matrix_rank(model.interpolation_matrix) == 2


def test_reconstruction_uses_training_statistics_and_interpolates_sensors(training):
    model = DGEIM(2, ["T", "speed"], center=True, scale_fields=True)
    model.fit(training)
    # Shift the test mean so recalculating statistics on test data would fail.
    test = scalar_snapshots(training["matrix"] + 100, fields=["T", "p", "speed"])
    prediction = model.reconstruct(test)
    expected = test["matrix"] - model.mean_snapshot[:, None]
    for field, layout in training["field_layout"].items():
        rows = slice(layout["start"], layout["stop"])
        expected[rows] /= model.field_scales[field]

    sensors = model.sensor_global_rows
    assert prediction["matrix"].shape == test["shape"]
    assert np.isfinite(prediction["matrix"]).all()
    np.testing.assert_allclose(prediction["processed_matrix"][sensors], expected[sensors])
    np.testing.assert_allclose(prediction["matrix"][sensors], test["matrix"][sensors])


def test_full_rank_recovers_training_snapshots(training):
    model = DGEIM(4, ["T"], center=False, scale_fields=False)
    train = scalar_snapshots(training["matrix"], fields=["T"])
    model.fit(train)
    assert model.pod_modes.shape == (6, 4)
    prediction = model.reconstruct(train)
    np.testing.assert_allclose(prediction["matrix"], train["matrix"], atol=1e-12)


def test_exhaustion_raises_instead_of_repeating_a_sensor(training):
    training["field_masks"]["T"][1] = False
    model = DGEIM(2, ["T"], center=False, scale_fields=False)
    with pytest.raises(ValueError, match="exhausted.*rank 2"):
        model.fit(training)


def test_vector_components_are_invalid_for_point_selection(channel):
    builder = SnapshotMatrixBuilder(fields=[{"path": "U", "vector_mode": "components"}])
    train = builder.build(channel.snapshots[:3], "velocity")
    with pytest.raises(ValueError, match="scalar or stored vector_magnitude"):
        DGEIM(1, ["U"]).fit(train)


def test_mask_option_requires_a_boolean():
    with pytest.raises(ValueError, match="apply_active_mask_to_norm must be a Boolean"):
        DGEIM(2, ["T"], apply_active_mask_to_norm="yes")
