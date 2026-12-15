"""The same channel data should give the same results in memory and on disk."""

import h5py
import numpy as np
import pytest

from examples.channel import field_rmse, matrices, split
from sensorfoam import (
    DGEIM,
    GEIMReconstructor,
    GEIMTrainer,
    PODCalculator,
    SnapshotMatrixBuilder,
    read_snapshot_matrix,
)

from .samples import scalar_snapshots


@pytest.fixture(scope="module")
def channel_data(channel, tmp_path_factory):
    """Build the two representations independently from the OpenFOAM files."""
    train, test = split(channel)
    builder = SnapshotMatrixBuilder(
        fields=[{"path": "T"}, {"path": "U", "vector_mode": "magnitude"}],
        storage="hdf5",
        output_directory=tmp_path_factory.mktemp("matrices"),
    )
    disk = builder.build(train, "train"), builder.build(test, "test")
    return matrices(channel), disk


def test_matrix_values_metadata_and_slices(channel_data):
    memory, disk = channel_data
    for expected, actual in zip(memory, disk):
        assert actual["matrix"] is None
        for key in ("shape", "snapshot_ids", "field_layout"):
            assert actual[key] == expected[key]
        np.testing.assert_array_equal(actual["volume_weights"], expected["volume_weights"])
        np.testing.assert_array_equal(read_snapshot_matrix(actual), expected["matrix"])
        # Cross the boundary between temperature and speed.
        block = read_snapshot_matrix(actual, rows=slice(382, 386), columns=1)
        np.testing.assert_array_equal(block, expected["matrix"][382:386, 1])


@pytest.mark.parametrize("limit, expected", [(1.0, "memory"), (1e-6, "hdf5")])
def test_auto_storage_obeys_memory_limit(channel, tmp_path, limit, expected):
    builder = SnapshotMatrixBuilder(
        fields=[{"path": "T"}], storage="auto", memory_limit_gb=limit,
        output_directory=tmp_path,
    )
    result = builder.build(channel.snapshots[:2], "auto")
    assert result["storage"] == expected
    assert read_snapshot_matrix(result).shape == (384, 2)


def test_pod_storage_consistency(channel_data):
    (train, _), (disk_train, _) = channel_data
    memory = PODCalculator(4).fit(train)
    disk = PODCalculator(4).fit(disk_train)
    np.testing.assert_allclose(disk["singular_values"], memory["singular_values"])
    # Singular vectors may differ by a sign. Compare their weighted overlaps.
    overlap = disk["pod_modes"].T @ (train["volume_weights"][:, None] * memory["pod_modes"])
    np.testing.assert_allclose(np.abs(overlap), np.eye(4), atol=1e-12)


def test_dgeim_storage_consistency(channel_data):
    (train, test), (disk_train, disk_test) = channel_data
    memory = DGEIM(4, ["T"])
    disk = DGEIM(4, ["T"])
    memory.fit(train)
    disk.fit(disk_train)
    np.testing.assert_array_equal(disk.sensor_global_rows, memory.sensor_global_rows)
    expected = memory.reconstruct(test)
    actual = disk.reconstruct(disk_test)
    np.testing.assert_allclose(actual["matrix"], expected["matrix"], atol=1e-12)
    assert field_rmse(test, expected, "T") == pytest.approx(2.04926, abs=5e-6)


def test_geim_storage_consistency(channel_data, tmp_path):
    (train, test), (disk_train, disk_test) = channel_data
    memory = GEIMTrainer(4, ["T"]).fit(train, tmp_path / "memory.h5")
    disk = GEIMTrainer(4, ["T"]).fit(disk_train, tmp_path / "disk.h5")
    for key in ("sensor_field_indices", "sensor_local_indices", "sensor_snapshot_ids"):
        np.testing.assert_array_equal(disk[key], memory[key])
    for key in ("interpolation_matrix", "scaling_factors"):
        np.testing.assert_allclose(disk[key], memory[key], atol=1e-12)

    expected = GEIMReconstructor(memory["model_path"]).reconstruct(test, rank=4)
    assert field_rmse(test, expected, "T") == pytest.approx(3.049437476, rel=1e-8)
    model = GEIMReconstructor(disk["model_path"])
    for source in (test, disk_test):
        for storage in ("memory", "hdf5"):
            output = tmp_path / f"{source['storage']}-to-{storage}.h5"
            result = model.reconstruct(source, rank=4, storage=storage, output_path=output)
            assert result["storage"] == storage
            actual = read_snapshot_matrix(result)
            np.testing.assert_allclose(actual, expected["matrix"], atol=1e-12)


@pytest.mark.parametrize("method", ["POD", "GEIM"])
def test_missing_hdf5_data_is_rejected(tmp_path, method):
    path = tmp_path / "broken.h5"
    with h5py.File(path, "w") as stream:
        stream.create_dataset("wrong_name", data=np.ones((4, 3)))
    result = scalar_snapshots(np.ones((4, 3)))
    result.update(storage="hdf5", matrix=None, hdf5_path=path)
    with pytest.raises(ValueError, match="does not contain /data"):
        if method == "POD":
            PODCalculator(1).fit(result)
        else:
            GEIMTrainer(1, ["T"]).fit(result, tmp_path / "model.h5")
