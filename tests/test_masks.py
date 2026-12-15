"""Masking restricts placement while keeping the full state available."""

import numpy as np
import pytest

from sensorfoam import GEIMTrainer, SnapshotMatrixBuilder

from .samples import scalar_snapshots


def test_region_and_field_masks_intersect_for_each_component(channel):
    builder = SnapshotMatrixBuilder([{"path": "T"}, {"path": "U", "vector_mode": "components"}])
    data = builder.build(channel.snapshots[:2], "channel")
    original = data["matrix"].copy()
    x, y, _ = data["mesh"][None]["centroids"].T
    region = x < 0.5
    lower = y < 0.2
    builder.mask_mesh_zones(data, {None: region})
    builder.mask_fields(data, {"T": lower, "U": ~lower})
    expected = np.concatenate([region & lower, np.tile(region & ~lower, 3)])
    np.testing.assert_array_equal(data["snapshot_mask"], expected)
    np.testing.assert_array_equal(data["matrix"], original)


@pytest.mark.parametrize("masked_norm, field, cell", [(True, "p", 0), (False, "T", 1)])
def test_mask_changes_norm_but_always_restricts_candidates(tmp_path, masked_norm, field, cell):
    # T has the largest full norm. Only p has a large accessible value.
    data = scalar_snapshots([[100], [1], [10], [50]])
    builder = SnapshotMatrixBuilder([{"path": "T"}, {"path": "p"}])
    builder.mask_fields(data, {"T": [False, True], "p": [True, False]})
    if masked_norm:
        trainer = GEIMTrainer(1, ["T", "p"])  # Active cells define the default norm.
    else:
        trainer = GEIMTrainer(1, ["T", "p"], apply_active_mask_to_norm=False)
    fit = trainer.fit(data, tmp_path / "model.h5")
    assert fit["sensor_field_paths"] == [field]
    assert fit["sensor_local_indices"][0] == cell


@pytest.mark.parametrize("kind, key", [("region", None), ("field", "p")])
@pytest.mark.parametrize("shape", [(1,), (2, 1), (1, 2)])
def test_invalid_existing_masks_cannot_broadcast(kind, key, shape):
    builder = SnapshotMatrixBuilder([{"path": "T"}, {"path": "p"}])
    data = scalar_snapshots([[1], [2], [3], [4]])
    data[f"{kind}_masks"][key] = np.ones(shape, dtype=bool)
    with pytest.raises(ValueError, match=f"Existing {kind} mask"):
        builder.mask_fields(data, {"T": [True, False]})
    assert data["field_masks"]["T"].all()
    assert data["snapshot_mask"].all()
