"""Analytical checks for Gaussian noise on normalized GEIM measurements."""

import numpy as np
import pytest

from sensorfoam import GEIMReconstructor, GEIMTrainer, NoiseSensitivityAnalyzer

from .samples import scalar_snapshots


@pytest.fixture
def model(tmp_path):
    # With one basis, a unit error in the normalized measurement adds [3, 4].
    train = scalar_snapshots([[3], [4]], fields=["T"])
    path = tmp_path / "model.h5"
    GEIMTrainer(1, ["T"]).fit(train, path)
    return GEIMReconstructor(path)


def test_noise_rms_includes_cell_volumes_and_bias(model):
    test = scalar_snapshots([[6], [8]], fields=["T"])
    cases = [(0.0, 0.1), (0.0, 0.2), (0.3, 0.2)]
    analysis = NoiseSensitivityAnalyzer(
        model, ranks=[1], noise_cases=cases, n_realizations=8
    ).run(test)

    # A single random coefficient scales the whole basis. Its second moment
    # is variance plus squared mean, even when the measurement is biased.
    norm_squared = 3**2 + 2 * 4**2
    expected = [np.sqrt(norm_squared * (mean**2 + sigma**2)) for mean, sigma in cases]
    assert analysis.trace_by_field[0, 0] == pytest.approx(norm_squared)
    np.testing.assert_allclose(analysis.theoretical_reconstruction_rms_by_field[0, :, 0], expected)
    np.testing.assert_allclose(analysis.global_theoretical_reconstruction_rms[0], expected)


def test_seeded_samples_and_normalization(model):
    test = scalar_snapshots([[6, 3], [8, 4]], fields=["T"])

    def samples(seed, normalized=False):
        analysis = NoiseSensitivityAnalyzer(
            model, ranks=[1], noise_cases=[(0, 0.1)], n_realizations=16, seed=seed
        ).run(test)
        return analysis.field_samples(
            comparison="reconstruction", rank=1, snapshot="case/1",
            field_path="T", normalized=normalized,
        )

    errors = samples(7)
    assert errors.shape == (1, 16)
    np.testing.assert_array_equal(errors, samples(7))
    assert not np.array_equal(errors, samples(8))
    reference_norm = np.sqrt(6**2 + 2 * 8**2)
    np.testing.assert_allclose(samples(7, normalized=True), errors / reference_norm)


@pytest.mark.parametrize("sigma", [0, -1, np.nan, np.inf])
def test_noise_standard_deviation_must_be_positive_and_finite(model, sigma):
    with pytest.raises(ValueError, match="standard deviation"):
        NoiseSensitivityAnalyzer(model, ranks=[1], noise_cases=[(0, sigma)], n_realizations=2)
