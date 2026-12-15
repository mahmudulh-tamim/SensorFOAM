"""Case discovery, snapshot ordering and the layout of vector fields."""

import numpy as np
import pytest

from sensorfoam import SnapshotManager, SnapshotMatrixBuilder


@pytest.mark.parametrize("include_zero", [False, True])
def test_discovery_and_numeric_time_order(tmp_path, include_zero):
    for folder in ("empty", "setup/constant", "setup/system", ".hidden/1", "initial/0"):
        (tmp_path / folder).mkdir(parents=True)
    for time in ("10", "0.5", "2", "0"):
        (tmp_path / "run" / time).mkdir(parents=True)

    manager = SnapshotManager(tmp_path, include_zero=include_zero)
    expected = ["0.5", "2", "10"]
    if include_zero:
        assert manager.case_names == ["initial", "run"]
        expected.insert(0, "0")
    else:
        assert manager.case_names == ["run"]
    assert manager.times_by_case["run"] == expected


def test_named_regions_and_missing_fields(tmp_path):
    case = tmp_path / "run"
    (case / "constant/fluid/polyMesh").mkdir(parents=True)
    for time in ("1", "2"):
        (case / time / "fluid").mkdir(parents=True)
        (case / time / "fluid/T").touch()
        (case / time / "p").touch()
    assert set(SnapshotManager(tmp_path).available_fields) == {"fluid/T", "p"}

    (case / "1/fluid/U").touch()
    with pytest.raises(ValueError, match="run/2.*Missing fields.*fluid/U"):
        SnapshotManager(tmp_path)


def test_explicit_split_keeps_catalog_order(channel):
    train, test = channel.create_split(training_snapshot_ids=["slow/2", "fast/3"])
    assert [s["snapshot_id"] for s in train] == ["fast/3", "slow/2"]
    assert test == [s for s in channel.snapshots if s not in train]


def test_seeded_split_repeats_without_overlap(channel):
    options = dict(case_fraction=0.5, time_fraction_per_case=0.5, random_seed=42)
    train, test = channel.create_split(**options)
    assert (train, test) == channel.create_split(**options)
    assert len(train) == 6
    ids = [s["snapshot_id"] for s in train + test]
    assert len(set(ids)) == len(ids) == 18


@pytest.mark.parametrize("ids, message", [
    ([], "at least one"),
    (["fast/1", "fast/1"], "duplicates"),
    (["missing/1"], "Unknown"),
])
def test_invalid_training_ids(channel, ids, message):
    with pytest.raises(ValueError, match=message):
        channel.create_split(training_snapshot_ids=ids)


def test_components_and_magnitude_use_the_same_cells(channel):
    snapshots = channel.snapshots[:3]
    components = SnapshotMatrixBuilder([{"path": "U", "vector_mode": "components"}])
    magnitude = SnapshotMatrixBuilder([{"path": "U", "vector_mode": "magnitude"}])
    vector = components.build(snapshots, "vector")
    speed = magnitude.build(snapshots, "speed")
    assert vector["shape"] == (3 * 384, 3)
    assert speed["shape"] == (384, 3)
    xyz = vector["matrix"].reshape(3, 384, 3)
    np.testing.assert_allclose(speed["matrix"], np.linalg.norm(xyz, axis=0))
    np.testing.assert_array_equal(vector["volume_weights"], np.tile(speed["volume_weights"], 3))
