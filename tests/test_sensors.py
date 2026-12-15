"""Verify measurement formulas independently of sensor placement."""

import h5py
import numpy as np
import pytest

from sensorfoam import DGEIM, GEIMReconstructor, GEIMTrainer, NoiseSensitivityAnalyzer, Sensor
from sensorfoam import SnapshotMatrixBuilder

from .samples import scalar_snapshots


def test_point_reads_local_cells_in_the_requested_order():
    data = scalar_snapshots([[0, 0], [0, 0], [2, 5], [3, 7]])
    pressure = Sensor(data, "p")
    np.testing.assert_array_equal(pressure.measure(data["matrix"], 1), [3, 7])
    readings = pressure.measure(data["matrix"], [1, 0, 1], column=0)
    np.testing.assert_array_equal(readings, [3, 2, 3])


@pytest.mark.parametrize("cell", [-1, 2, 0.5, True, [[0]]])
def test_invalid_cell_cannot_read_another_field(cell):
    data = scalar_snapshots([[1], [2], [3], [4]])
    with pytest.raises(ValueError, match="[Cc]ell"):
        Sensor(data, "T").measure(data["matrix"], cell)


@pytest.mark.parametrize("definition", [
    {"type": "unknown"},
    {"type": "vector_magnitude"},
    {"type": "volume_average"},
    {"type": "volume_average", "radius": 0},
    {"type": "gaussian", "sigma": True},
])
def test_invalid_definition_fails_before_selection(definition):
    data = scalar_snapshots([[1], [2]], fields=["T"])
    with pytest.raises(ValueError):
        Sensor(data, "T", definition)


def test_vector_measurement_matches_precomputed_speed(channel):
    components = SnapshotMatrixBuilder([{"path": "U", "vector_mode": "components"}])
    magnitudes = SnapshotMatrixBuilder([{"path": "U", "vector_mode": "magnitude"}])
    snapshots = channel.snapshots[:3]
    vector = components.build(snapshots, "vector")
    speed = magnitudes.build(snapshots, "speed")
    cells = [0, 12, 200]
    actual = Sensor(vector, "U").measure(vector["matrix"], cells)
    sensor = Sensor(speed, "U", {"type": "vector_magnitude"})
    np.testing.assert_allclose(actual, sensor.measure(speed["matrix"], cells))
    fit = DGEIM(1, ["U"], sensor_definitions={"U": sensor.definition}).fit(speed)
    assert fit["sensor_types"] == ["vector_magnitude"]


def test_volume_average_excludes_the_radius_boundary():
    data = scalar_snapshots([[2], [5], [90]], fields=["T"])
    sensor = Sensor(data, "T", {"type": "volume_average", "radius": 2.0})
    # At cell zero the third cell lies exactly two units away.
    readings = sensor.measure(data["matrix"], [0, 2], column=0)
    np.testing.assert_allclose(readings, [(2 + 2 * 5) / 3, (2 * 5 + 3 * 90) / 5])


@pytest.mark.parametrize("definition", [
    {"type": "volume_average", "radius": 1.5},
    {"type": "gaussian", "sigma": 0.8},
])
def test_dgeim_matches_spatial_readings_at_each_rank(definition):
    train = scalar_snapshots([[1, 2, 3], [1, 5, 2], [8, 1, 3]], fields=["T"])
    test = scalar_snapshots([[5, 3], [3, 4], [9, 1]], fields=["T"])
    model = DGEIM(2, ["T"], sensor_definitions={"T": definition})
    fit = model.fit(train)
    sensor = Sensor(train, "T", definition)
    cells = fit["sensor_local_indices"]
    np.testing.assert_allclose(fit["interpolation_matrix"], sensor.measure(fit["pod_modes"], cells))
    for rank in (1, 2):
        prediction = model.reconstruct(test, rank=rank)
        expected = sensor.measure(test["matrix"], cells[:rank])
        actual = sensor.measure(prediction["matrix"], cells[:rank])
        np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_gaussian_readings_survive_hdf5_reload_and_noise_analysis(tmp_path):
    train = scalar_snapshots([[1, 2, 3], [1, 5, 2], [8, 1, 3]], fields=["T"])
    test = scalar_snapshots([[5, 3], [3, 4], [9, 1]], fields=["T"])
    definition = {"type": "gaussian", "sigma": 0.8}
    fit = GEIMTrainer(2, ["T"], {"T": definition}).fit(train, tmp_path / "model.h5")
    model = GEIMReconstructor(fit["model_path"])
    sensor = Sensor(test, "T", definition)
    raw = sensor.measure(test["matrix"], fit["sensor_local_indices"])
    normalized = raw / fit["scaling_factors"][:, None]
    np.testing.assert_allclose(model.measure(test, rank=2), normalized)

    path = tmp_path / "test.h5"
    with h5py.File(path, "w") as stream:
        stream.create_dataset("data", data=test["matrix"])
    disk = dict(test, storage="hdf5", matrix=None, hdf5_path=path)
    np.testing.assert_allclose(model.measure(disk, rank=2), normalized)
    prediction = model.reconstruct(disk, rank=2, storage="memory")
    np.testing.assert_allclose(sensor.measure(prediction["matrix"], fit["sensor_local_indices"]), raw)

    # Negligible noise leaves the clean interpolation error for each snapshot.
    analysis = NoiseSensitivityAnalyzer(
        model, ranks=[2], noise_cases=[(0, 1e-14)], n_realizations=4
    ).run(disk)
    error = prediction["matrix"] - test["matrix"]
    expected = np.sqrt(np.sum(test["volume_weights"][:, None] * error**2, axis=0))
    for i, snapshot in enumerate(test["snapshot_ids"]):
        samples = analysis.field_samples(comparison="true", rank=2, snapshot=snapshot, field_path="T")
        np.testing.assert_allclose(samples, expected[i], atol=1e-11)


def test_dgeim_can_combine_a_spatial_average_and_a_point_at_one_location():
    """A center used for temperature remains available for pressure."""
    train = scalar_snapshots([[1, 2, 3], [1, 5, 2], [8, 1, 3], [1, 4, 2]])
    train["region_masks"][None][1] = False
    definitions = {"T": {"type": "volume_average", "radius": 1.5}}
    model = DGEIM(2, ["T", "p"], sensor_definitions=definitions)
    fit = model.fit(train)
    assert fit["sensor_field_paths"] == ["T", "p"]
    assert fit["sensor_types"] == ["volume_average", "point"]
    np.testing.assert_array_equal(fit["sensor_local_indices"], [0, 0])

    test = scalar_snapshots([[10], [16], [4], [5]])
    values = model.reconstruct(test)["matrix"][:, 0]
    # Cell one cannot host a sensor but contributes twice the volume of cell zero.
    assert (values[0] + 2 * values[1]) / 3 == pytest.approx(14)
    assert values[2] == pytest.approx(4)
    np.testing.assert_array_equal(train["region_masks"][None], [True, False])
