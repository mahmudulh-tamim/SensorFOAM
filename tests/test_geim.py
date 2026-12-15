"""Point GEIM reference values and measurement rules for the other sensor types."""

import h5py
import numpy as np
import pytest

from sensorfoam import GEIMReconstructor, GEIMTrainer, SnapshotMatrixBuilder

from .samples import scalar_snapshots


def test_point_geim_matches_paper_era_reference(tmp_path):
    """Use the archived point-GEIM example with an unobserved leading field."""
    train = scalar_snapshots([
        [1, 2, 5, 3, 9, 4],
        [2, 7, 1, 8, 3, 11],
        [3, 1, 9, 2, 12, 5],
        [5, 10, 4, 13, 6, 17],
    ])
    test = scalar_snapshots([[3, 6, 10], [5, 9, 14], [8, 15, 23], [12, 21, 31]])
    path = tmp_path / "model.h5"
    fit = GEIMTrainer(rank=2, observable_fields=["p"]).fit(train, path)

    # The archived reference chose column 6, then the residual of column 3.
    # Subtract 4/17 of the first basis to zero out the first measurement.
    first = np.array([4, 11, 5, 17])
    second = np.array([5, 1, 9, 4]) - (4 / 17) * first
    basis = np.column_stack([first, second])
    assert fit["sensor_snapshot_ids"] == ["case/6", "case/3"]
    np.testing.assert_array_equal(fit["sensor_field_indices"], [1, 1])
    np.testing.assert_array_equal(fit["sensor_local_indices"], [1, 0])
    np.testing.assert_allclose(fit["scaling_factors"], [17, second[2]])
    np.testing.assert_allclose(fit["interpolation_matrix"], [[1, 0], [5 / second[2], 1]])
    with h5py.File(path) as model:
        np.testing.assert_allclose(model["basis_matrix"][:], basis, atol=1e-12)

    # Solve the unscaled measurement equations independently at both ranks.
    model = GEIMReconstructor(path)
    for rank in (1, 2):
        rows = [3, 2][:rank]
        coefficients = np.linalg.solve(basis[rows, :rank], test["matrix"][rows])
        expected = basis[:, :rank] @ coefficients
        actual = model.reconstruct(test, rank=rank)["matrix"]
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("kind", ["point", "volume_average", "gaussian"])
def test_measurement_after_reload(kind, tmp_path):
    """Check training and prediction against explicit weights at cell zero."""
    train = scalar_snapshots([[2], [5], [11]], fields=["p"])
    test = scalar_snapshots([[7], [4], [3]], fields=["p"])
    definition = {"type": kind}
    if kind == "point":
        weights = np.array([1, 0, 0])
    elif kind == "volume_average":
        definition["radius"] = 1.5
        weights = np.array([1, 2, 0])
    else:
        definition["sigma"] = 1.5
        distances = np.array([0, 1, 2])
        weights = np.array([1, 2, 3]) * np.exp(-distances**2 / (2 * 1.5**2))

    trainer = GEIMTrainer(1, ["p"], sensor_definitions={"p": definition})
    path = tmp_path / "sensor.h5"
    fit = trainer.fit(train, path, candidate_indices_by_field={"p": np.array([0])})
    scale = np.average([2, 5, 11], weights=weights)
    assert fit["sensor_types"] == [kind]
    assert fit["scaling_factors"][0] == pytest.approx(scale)
    prediction = GEIMReconstructor(path).reconstruct(test, rank=1)
    measurement = np.average([7, 4, 3], weights=weights)
    np.testing.assert_allclose(prediction["matrix"], train["matrix"] * measurement / scale)


def test_vector_magnitude_uses_all_components(channel, tmp_path):
    builder = SnapshotMatrixBuilder(fields=[{"path": "U", "vector_mode": "components"}])
    train = builder.build(channel.snapshots[:1], "velocity")
    # A known 3-4-12 vector has length 13. The other cells have speeds below 1.
    components = train["matrix"].reshape(3, -1)
    components[:, 7] = [3, 4, 12]
    with pytest.warns(RuntimeWarning, match="nonlinear"):
        fit = GEIMTrainer(1, ["U"]).fit(train, tmp_path / "velocity.h5")
    assert fit["sensor_types"] == ["vector_magnitude"]
    assert fit["sensor_local_indices"][0] == 7
    assert fit["scaling_factors"][0] == pytest.approx(13)

    gaussian = {"U": {"type": "gaussian", "sigma": 1.0}}
    with pytest.raises(ValueError, match="Gaussian sensor"):
        GEIMTrainer(1, ["U"], gaussian).fit(train, tmp_path / "invalid.h5")


@pytest.mark.parametrize("sigma", [None, 0.0, -1.0, np.inf, np.nan])
def test_gaussian_width_must_be_positive_and_finite(sigma, tmp_path):
    train = scalar_snapshots([[1], [2]], fields=["p"])
    definition = {"p": {"type": "gaussian", "sigma": sigma}}
    with pytest.raises(ValueError, match="Gaussian sensor"):
        GEIMTrainer(1, ["p"], definition).fit(train, tmp_path / "model.h5")


def test_dead_radius_exhausts_candidates_without_changing_input(tmp_path):
    train = scalar_snapshots([[3, 5, 8], [4, 7, 11]], fields=["p"])
    trainer = GEIMTrainer(2, ["p"], dead_radius=2.0)
    with pytest.raises(ValueError, match="Candidate exhaustion.*basis 2"):
        trainer.fit(train, tmp_path / "model.h5")
    assert train["region_masks"][None].all()
    assert train["field_masks"]["p"].all()


@pytest.mark.parametrize("options, message", [
    ({"rank": 0}, "rank"),
    ({"rank": -1}, "rank"),
    ({"observable_fields": ["p", "p"]}, "duplicates"),
    ({"norm": "l2"}, "norm"),
    ({"dead_radius_scope": "world"}, "dead_radius_scope"),
    ({"dead_radius": 0}, "dead_radius"),
])
def test_invalid_configuration(options, message):
    settings = {"rank": 1, "observable_fields": ["p"]}
    with pytest.raises(ValueError, match=message):
        GEIMTrainer(**(settings | options))
