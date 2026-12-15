"""Numerical counterexamples with small, independently checkable solutions."""

import numpy as np
import pytest

from sensorfoam import DGEIM, GEIMReconstructor, GEIMTrainer, NoiseSensitivityAnalyzer
from sensorfoam._numerics import check_interpolation

from .samples import scalar_snapshots


def test_condition_number_tracks_the_leading_system_at_each_rank():
    # A measurement perturbation of 1e-10 can shift the second coefficient by one.
    matrix = np.diag([1.0, 1e-10])
    with pytest.warns(RuntimeWarning, match="rank 2"):
        conditions = check_interpolation(matrix)
    np.testing.assert_allclose(conditions, [1, 1e10])
    np.testing.assert_allclose(np.linalg.solve(matrix, [0, 1e-10]), [0, 1])


def test_singular_prefix_is_rejected_even_if_full_system_is_invertible():
    with pytest.raises(ValueError, match="singular.*rank 1"):
        check_interpolation(np.array([[0., 1.], [1., 0.]]))


def test_dgeim_cannot_select_a_null_pod_direction():
    data = scalar_snapshots([[1, 2], [3, 5]], fields=["T"])
    # Two centered columns are negatives of each other.
    with pytest.raises(ValueError, match="numerical POD rank 1"):
        DGEIM(2, ["T"], center=True).fit(data)


def test_overlapping_sensors_cannot_supply_two_identical_equations():
    data = scalar_snapshots([[1, 2], [3, 5]], fields=["T"])
    definitions = {"T": {"type": "volume_average", "radius": 2.0}}
    model = DGEIM(2, ["T"], center=False, sensor_definitions=definitions)
    with pytest.raises(ValueError, match="singular"):
        model.fit(data)


def test_failed_training_preserves_the_previous_model(tmp_path):
    data = scalar_snapshots([[2, 3], [3, 2]], fields=["T"])
    path = tmp_path / "model.h5"
    GEIMTrainer(1, ["T"]).fit(data, path)
    original = path.read_bytes()
    with pytest.raises(ValueError, match="Candidate exhaustion"):
        GEIMTrainer(2, ["T"], overwrite=True, dead_radius=5).fit(data, path)
    assert path.read_bytes() == original
    assert GEIMReconstructor(path).trained_rank == 1


def test_dead_radius_skips_an_exhausted_field(tmp_path):
    data = scalar_snapshots([[8, 4], [2, 1], [1, 2], [2, 4]])
    # Temperature has one accessible center. Pressure retains its other cell.
    data["field_masks"]["T"][1] = False
    trainer = GEIMTrainer(2, ["T", "p"], dead_radius=0.5, apply_active_mask_to_norm=False)
    fit = trainer.fit(data, tmp_path / "model.h5")
    assert fit["sensor_field_paths"] == ["T", "p"]
    np.testing.assert_array_equal(fit["sensor_local_indices"], [0, 1])


@pytest.mark.parametrize("key, value", [("matrix", np.nan), ("volume_weights", -1.)])
def test_geim_rejects_invalid_state_even_in_unobserved_rows(key, value, tmp_path):
    data = scalar_snapshots([[1], [2], [3], [4]])
    data[key][-1] = value
    with pytest.raises(ValueError, match="finite"):
        GEIMTrainer(1, ["T"]).fit(data, tmp_path / "invalid.h5")


def test_noise_response_matches_direct_measurement_perturbations(tmp_path):
    train = scalar_snapshots([[1, 3], [4, 2], [8, 1], [3, 2]])
    test = scalar_snapshots([[2], [5], [3], [6]])
    fit = GEIMTrainer(2, ["T"]).fit(train, tmp_path / "model.h5")
    model = GEIMReconstructor(fit["model_path"])
    analysis = NoiseSensitivityAnalyzer(
        model, ranks=[2], noise_cases=[(0.3, 0.2)], n_realizations=4
    ).run(test)

    # Increase one normalized reading by one, then repeat for the other sensor.
    baseline = model.reconstruct(test, rank=2)["matrix"]
    response = []
    for row, scale in zip(fit["sensor_local_indices"], fit["scaling_factors"]):
        shifted = test["matrix"].copy()
        shifted[row] += scale
        prediction = model.reconstruct(dict(test, matrix=shifted), rank=2)["matrix"]
        response.append((prediction - baseline)[:, 0])
    weighted = np.sqrt(test["volume_weights"])[:, None] * np.column_stack(response)
    variance = 0.2**2 * np.sum(weighted**2)
    bias_squared = np.sum((weighted @ [0.3, 0.3])**2)
    assert analysis.global_theoretical_reconstruction_rms[0, 0] == pytest.approx(
        np.sqrt(variance + bias_squared)
    )
    assert analysis.global_lambda[0] == pytest.approx(np.linalg.norm(weighted, ord=2))
