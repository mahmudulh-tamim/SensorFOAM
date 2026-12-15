"""Check the published study's full-domain setup against the local case files."""

import os
from pathlib import Path

import numpy as np
import pytest

from sensorfoam import (
    GEIMErrorAnalysis,
    GEIMReconstructor,
    GEIMTrainer,
    NoiseSensitivityAnalyzer,
    SnapshotManager,
    SnapshotMatrixBuilder,
)

pytestmark = pytest.mark.integration

PRESSURE = "fluidRegion/p"
TEMPERATURE = "fluidRegion/T"
FAST = "neutroRegion/flux0"
THERMAL = "neutroRegion/flux5"
OBSERVABLES = [PRESSURE, THERMAL, FAST, TEMPERATURE]


@pytest.fixture(scope="module")
def paper_manager():
    default = Path(__file__).resolve().parents[2] / "test_data/msfr/case_space"
    source = Path(os.environ.get("SENSORFOAM_CASE_SPACE", default)).expanduser()
    if not source.is_dir():
        pytest.fail(f"Missing case_space at {source}. See tests/README.md for setup.")
    return SnapshotManager(source)


def test_regional_wedge_projection(paper_manager):
    """Both regions share the same planar mesh in the paper figures."""
    from matplotlib import rc_context
    from matplotlib.figure import Figure

    from sensorfoam.visualization import MeshVisualizer2D

    fields = [{"path": TEMPERATURE}, {"path": FAST}]
    mesh = SnapshotMatrixBuilder(fields=fields, storage="memory").build(
        paper_manager.snapshots[:1], "test"
    )
    with rc_context():
        view = MeshVisualizer2D(
            paper_manager, mesh, orientation="yz", geometry_mask_resolution=50, save_plots=False
        )
        for region in ("fluidRegion", "neutroRegion"):
            axis = Figure().subplots()
            view.add_mesh_edges(axis, region)
            edges = np.asarray(axis.collections[0].get_segments())
            # The wedge projects to 8,828 vertices and 8,595 cells.
            # Euler's formula gives E = V + cells - 1 for this connected mesh.
            assert edges.shape == (17_423, 2, 2)
            assert np.isfinite(edges).all()
            assert len(np.unique(edges.reshape(-1, 2), axis=0)) == 8_828


@pytest.fixture(scope="module")
def paper_model(tmp_path_factory, paper_manager):
    """Read all 200 snapshots once and share one rank-16 fit across the checks."""
    training_ids = [
        f"{case}/{time}" for case in (4, 1, 5, 6, 9, 8, 3) for time in range(1, 21)
    ]
    train, test = paper_manager.create_split(training_snapshot_ids=training_ids)
    assert {s["snapshot_id"] for s in test} == {
        f"{case}/{time}" for case in (2, 7, 10) for time in range(1, 21)
    }

    # Preserve the notebook's row order. Speed occupies one row per cell.
    fields = [{"path": path} for path in OBSERVABLES]
    fields.append({"path": "fluidRegion/U", "vector_mode": "magnitude"})
    fields.extend({"path": f"neutroRegion/flux{i}"} for i in range(1, 5))
    fields.extend({"path": f"neutroRegion/prec{i}"} for i in range(8))
    builder = SnapshotMatrixBuilder(fields=fields, storage="memory")
    training = builder.build(train, "train")
    testing = builder.build(test, "test")
    assert training["shape"] == (146115, 140)
    assert testing["shape"] == (146115, 60)

    path = tmp_path_factory.mktemp("paper") / "model.h5"
    trainer = GEIMTrainer(rank=16, observable_fields=OBSERVABLES, norm="weighted_l2")
    summary = trainer.fit(training, path)
    return summary, GEIMReconstructor(path), testing


def test_sensor_selection(paper_model):
    """The order matters because each prefix forms a lower-rank model."""
    summary, _, _ = paper_model
    expected = [FAST, PRESSURE, PRESSURE] + [TEMPERATURE] * 9
    expected += [THERMAL, TEMPERATURE, TEMPERATURE, THERMAL]
    assert summary["sensor_field_paths"] == expected


@pytest.mark.parametrize("rank, reference", [(4, 2.450050e-3), (16, 2.201947e-4)])
def test_mean_global_interpolation_error(paper_model, rank, reference):
    """Compute the volume-weighted relative error per snapshot before averaging."""
    _, model, testing = paper_model
    truth = testing["matrix"]
    result = model.reconstruct(testing, rank=rank)
    prediction = result["matrix"]
    weights = testing["volume_weights"][:, None]
    error_squared = np.sum(weights * (truth - prediction) ** 2, axis=0)
    norm_squared = np.sum(weights * truth**2, axis=0)
    mean_error = np.mean(np.sqrt(error_squared / norm_squared))
    assert mean_error == pytest.approx(reference, rel=1e-6)

    analysis = GEIMErrorAnalysis(testing, model.model_path)
    report = analysis.reconstruction_errors(result)
    np.testing.assert_allclose(report["global"]["relative"], np.sqrt(error_squared / norm_squared))


def test_projection_error_matches_paper_reference(paper_model):
    """The best weighted rank-16 fit provides a lower bound on interpolation error."""
    _, model, testing = paper_model
    analyzer = GEIMErrorAnalysis(testing, model.model_path)
    projection = analyzer.projection_errors(16)
    assert projection["global"]["relative_stats"]["mean"] == pytest.approx(1.255951e-4, rel=1e-6)


def test_theoretical_noise_intercepts(paper_model):
    """Figure 5 reports log10(sqrt(trace)) to three decimal places."""
    _, model, testing = paper_model
    # The trace depends on the trained model, so two draws suffice here.
    analysis = NoiseSensitivityAnalyzer(
        model, ranks=[16], noise_cases=[(0.0, 1.0)], n_realizations=2, seed=0
    ).run(testing)
    expected = {
        PRESSURE: 4.622,
        TEMPERATURE: 2.775,
        "fluidRegion/U": 0.778,
        FAST: 17.287,
        THERMAL: 16.872,
        "neutroRegion/prec0": 17.485,
        "neutroRegion/prec4": 17.329,
        "neutroRegion/prec7": 15.156,
    }
    for field, reference in expected.items():
        trace = analysis.trace_by_field[0, analysis.field_index(field)]
        assert 0.5 * np.log10(trace) == pytest.approx(reference, abs=0.0005)
    assert 0.5 * np.log10(analysis.global_trace[0]) == pytest.approx(18.410, abs=0.0005)
