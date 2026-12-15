"""Small reference calculations for model-independent error analysis."""

import h5py
import numpy as np
import pytest

from sensorfoam import DGEIM, GEIMErrorAnalysis, GEIMReconstructor, GEIMTrainer
from sensorfoam.analysis import BasisErrorAnalysis, ErrorAnalysis

from .samples import scalar_snapshots


def test_per_field_and_global_relative_errors_use_the_correct_denominators():
    truth = scalar_snapshots([[3, 0], [0, 0], [4, 8], [0, 0]])
    prediction = scalar_snapshots([[0, 1], [0, 0], [0, 8], [0, 2]])
    analyzer = BasisErrorAnalysis(truth, np.eye(4), quantiles=[0.25, 0.75])
    report = analyzer.reconstruction_errors(prediction)

    # The second temperature snapshot is zero. Its relative error is undefined.
    temperature = report["fields"]["T"]
    np.testing.assert_allclose(temperature["absolute"], [3, 1])
    np.testing.assert_allclose(temperature["relative"], [1, np.nan])
    assert temperature["relative_stats"]["mean"] == 1

    # Snapshot two has absolute error sqrt(1 + 2*2**2) and truth norm 8.
    total = report["global"]
    np.testing.assert_allclose(total["absolute"], [5, 3])
    np.testing.assert_allclose(total["relative"], [1, 3 / 8])
    assert total["absolute_stats"] == pytest.approx({
        "mean": 4, "median": 4, "max": 5, "q25": 3.5, "q75": 4.5
    })


def test_base_class_requires_a_basis_provider():
    with pytest.raises(TypeError):
        ErrorAnalysis(scalar_snapshots([[1], [2]], fields=["T"]))


def test_masked_vector_norm_repeats_physical_cells_across_component_blocks():
    truth = scalar_snapshots(np.ones((9, 1)), fields=["U"])
    layout = truth["field_layout"]["U"]
    layout.update(field_type="vector_components", number_of_cells=3)
    truth["region_masks"][None] = [True, True, False]
    truth["field_masks"]["U"] = [False, True, True]
    truth["volume_weights"] = np.tile([1., 2., 3.], 3)
    prediction = dict(truth, matrix=np.array([[21, 4, 21, 21, 5, 21, 21, 1, 21]]).T)
    basis = np.ones((9, 1))
    for norm, expected in [("weighted_l2", np.sqrt(50)), ("linf", 4)]:
        analyzer = BasisErrorAnalysis(
            truth, basis, norm=norm, use_active_masks=True, row_chunk_size=2
        )
        error = analyzer.reconstruction_errors(prediction)["fields"]["U"]
        assert error["absolute"][0] == pytest.approx(expected)


def test_projection_uses_the_reporting_mask_and_volume_weights():
    truth = scalar_snapshots([[2], [5], [99]], fields=["T"])
    truth["field_masks"]["T"][2] = False
    analyzer = BasisErrorAnalysis(
        truth, np.ones((3, 1)), use_active_masks=True, row_chunk_size=1
    )
    report = analyzer.projection_errors(1)
    # The best constant is (2 + 2*5) / 3 = 4. The third row is outside the domain.
    assert report["global"]["absolute"][0] == pytest.approx(np.sqrt(6))
    assert report["condition_number"] == pytest.approx(1)


@pytest.mark.parametrize("storage", ["memory", "hdf5"])
def test_geim_against_independent_dense_least_squares(tmp_path, storage):
    train = scalar_snapshots([[1, 0], [2, 2], [3, 1], [1, 5]])
    truth = scalar_snapshots([[2, 4], [3, 0], [4, 1], [2, 8]])
    if storage == "hdf5":
        with h5py.File(tmp_path / "truth.h5", "w") as stream:
            stream["data"] = truth["matrix"]
        source = dict(truth, storage="hdf5", matrix=None, hdf5_path=tmp_path / "truth.h5")
    else:
        source = truth

    path = tmp_path / "model.h5"
    GEIMTrainer(2, ["p"]).fit(train, path)
    model = GEIMReconstructor(path)
    analyzer = GEIMErrorAnalysis(source, path, row_chunk_size=1)
    predictions = {
        r: model.reconstruct(source, r, output_path=tmp_path / f"prediction_{r}.h5")
        for r in (2, 1)
    }
    errors = analyzer.analyze_reconstructions(predictions)
    projections = analyzer.analyze_projections([2, 1])
    assert list(errors) == list(projections) == [1, 2]

    weights = np.sqrt(truth["volume_weights"])[:, None]
    target = weights * truth["matrix"]
    with h5py.File(path) as model_file:
        for rank in (1, 2):
            design = weights * model_file["basis_matrix"][:, :rank]
            best = design @ np.linalg.lstsq(design, target, rcond=None)[0]
            expected = np.linalg.norm(target - best, axis=0)
            actual = projections[rank]["global"]["absolute"]
            np.testing.assert_allclose(actual, expected, atol=1e-12)
            assert np.all(actual <= errors[rank]["global"]["absolute"] + 1e-12)


def test_undefined_relative_errors_have_nan_statistics():
    truth = scalar_snapshots([[0], [0]], fields=["p"])
    report = BasisErrorAnalysis(truth, np.eye(2)).reconstruction_errors(truth)
    assert np.isnan(list(report["global"]["relative_stats"].values())).all()


def test_snapshot_alignment_is_checked():
    truth = scalar_snapshots([[1, 2], [2, 3]], fields=["p"])
    analyzer = BasisErrorAnalysis(truth, np.eye(2))
    with pytest.raises(ValueError, match="order"):
        analyzer.reconstruction_errors(dict(truth, snapshot_ids=["case/2", "case/1"]))
    with pytest.raises(ValueError, match="shapes"):
        analyzer.reconstruction_errors(dict(truth, shape=(1, 2)))


def test_rank_deficiency_and_invalid_ranks_are_rejected():
    truth = scalar_snapshots([[1], [2]], fields=["p"])
    analyzer = BasisErrorAnalysis(truth, np.ones((2, 2)))
    with pytest.raises(ValueError, match="numerical rank"):
        analyzer.projection_errors(2)
    for rank in (0, 3, 1.5, True):
        with pytest.raises(ValueError, match="rank"):
            analyzer.projection_errors(rank)


def test_nonfinite_basis_values_are_rejected_before_projection():
    truth = scalar_snapshots([[1], [2]], fields=["p"])
    analyzer = BasisErrorAnalysis(truth, np.array([[1], [np.nan]]))
    with pytest.raises(ValueError, match="nonfinite"):
        analyzer.projection_errors(1)


def test_model_and_reference_field_order_must_match(tmp_path):
    truth = scalar_snapshots([[1], [2], [4], [7]])
    path = tmp_path / "model.h5"
    GEIMTrainer(1, ["T"]).fit(truth, path)
    reordered = scalar_snapshots(truth["matrix"], fields=["p", "T"])
    with pytest.raises(ValueError, match="field order"):
        GEIMErrorAnalysis(reordered, path)


def test_dgeim_prediction_and_unscaled_pod_basis_use_the_same_reports():
    train = scalar_snapshots([[2, 5], [1, 0], [3, 2], [1, 3]])
    model = DGEIM(2, ["T"], center=False, scale_fields=False)
    fit = model.fit(train)
    analyzer = BasisErrorAnalysis(train, fit["pod_modes"])
    errors = analyzer.reconstruction_errors(model.reconstruct(train))
    projection = analyzer.projection_errors(2)
    np.testing.assert_allclose(errors["global"]["absolute"], 0, atol=1e-12)
    np.testing.assert_allclose(projection["global"]["absolute"], 0, atol=1e-12)

    # DGEIM can still reconstruct anonymous columns, but their order is unknown.
    anonymous = train.copy()
    del anonymous["snapshot_ids"]
    prediction = model.reconstruct(anonymous)
    with pytest.raises(ValueError, match="snapshot IDs"):
        analyzer.reconstruction_errors(prediction)
