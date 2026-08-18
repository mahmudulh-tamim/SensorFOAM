"""Noise-sensitivity analysis for a trained SensorFOAM GEIM model.

This module replaces the numerical part of the legacy paper class
``NoiseSensitivityErrorCalculator``.

Design goals
------------
1. Use the modern SensorFOAM data flow:
       GEIMReconstructor + SnapshotMatrixBuilder result dictionary.
2. Preserve the paper experiment:
       - Gaussian noise is added to the *normalized sensor measurements*.
       - One noise matrix is generated for each (rank, sigma) pair and reused
         for every testing snapshot, as in the legacy implementation.
       - Field errors use the same volume-weighted L2 norm used by the paper.
       - Global errors are the Euclidean norm of the field-wise errors.
       - The theoretical P, trace(P), Lambda, and empirical W quantities use
         the same mathematics as the legacy implementation.
3. Avoid constructing complete noisy state matrices when only error norms are
   required.  The code works field by field instead.
4. Keep analysis separate from plotting.  See ``noise_sensitivity_plotter.py``.

Matrix convention
-----------------
SensorFOAM snapshot matrices use:
    rows    = degrees of freedom
    columns = snapshots

The GEIM model is assumed to have been trained on a compatible field layout.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np

from ..snapshots.snapshot_matrix_builder import read_snapshot_matrix


class GEIMReconstructorLike(Protocol):
    """Small public interface needed from ``GEIMReconstructor``.

    A Protocol documents the attributes this analysis needs without coupling
    the module to a concrete implementation class.
    """

    trained_rank: int
    model_path: Path
    field_layout: dict[str, dict[str, object]]
    sensor_definitions: dict[str, dict[str, object]]
    sensor_field_paths: list[str]
    sensor_local_indices: np.ndarray
    sensor_types: list[str]
    scaling_factors: np.ndarray
    interpolation_matrix: np.ndarray




@dataclass(frozen=True, slots=True)
class GaussianNoiseCase:
    """One independent Gaussian sensor-noise experiment.

    The same scalar mean and standard deviation are applied independently to
    every active GEIM sensor at the selected rank.

    Args:
        mean:
            Mean of the additive sensor noise.

        standard_deviation:
            Positive Gaussian standard deviation.
    """

    mean: float
    standard_deviation: float


@dataclass(slots=True)
class NoiseSensitivityResult:
    """Numerical results from one GEIM noise-sensitivity experiment.

    Array shapes
    ------------
    field_true_errors:
        (n_ranks, n_noise_cases, n_snapshots, n_realizations, n_fields)

    field_reconstruction_errors:
        same shape as ``field_true_errors``

    global_true_errors:
        (n_ranks, n_noise_cases, n_snapshots, n_realizations)

    global_reconstruction_errors:
        same shape as ``global_true_errors``

    field_reference_norms:
        (n_snapshots, n_fields)

    trace_by_field, lambda_by_field:
        (n_ranks, n_fields)

    global_trace, global_lambda:
        (n_ranks,)

    empirical_w_by_field:
        (n_ranks, n_noise_cases, n_fields)

    global_empirical_w:
        (n_ranks, n_noise_cases)
    """

    ranks: np.ndarray
    noise_means: np.ndarray
    noise_standard_deviations: np.ndarray
    snapshot_ids: list[str]
    field_paths: list[str]
    n_realizations: int
    norm: str
    seed: int

    field_true_errors: np.ndarray
    field_reconstruction_errors: np.ndarray
    global_true_errors: np.ndarray
    global_reconstruction_errors: np.ndarray

    field_reference_norms: np.ndarray

    trace_by_field: np.ndarray
    lambda_by_field: np.ndarray
    global_trace: np.ndarray
    global_lambda: np.ndarray

    bias_quadratic_by_field: np.ndarray
    global_bias_quadratic: np.ndarray
    theoretical_reconstruction_rms_by_field: np.ndarray
    global_theoretical_reconstruction_rms: np.ndarray

    empirical_w_by_field: np.ndarray
    global_empirical_w: np.ndarray

    @property
    def noise_levels(self) -> np.ndarray:
        """Backward-compatible alias for the Gaussian standard deviations."""
        return self.noise_standard_deviations

    @property
    def noise_data(self) -> list[tuple[float, float]]:
        """Return noise cases in the legacy ``(mean, sigma)`` representation."""
        return list(
            zip(
                self.noise_means.tolist(),
                self.noise_standard_deviations.tolist(),
            )
        )

    def common_mean_to_sigma_ratio(
        self,
        *,
        rtol: float = 1e-10,
        atol: float = 1e-14,
    ) -> float | None:
        """Return ``mean / sigma`` when every noise case has the same ratio.

        If the ratio is constant, all noise cases are scaled versions of one
        common Gaussian distribution.  In that case the theoretical
        reconstruction RMS remains proportional to sigma and a log-log
        intercept is meaningful.

        Returns ``None`` when the ratios differ.
        """
        ratios = (
            self.noise_means
            / self.noise_standard_deviations
        )

        if np.allclose(
            ratios,
            ratios[0],
            rtol=rtol,
            atol=atol,
        ):
            return float(ratios[0])

        return None

    def rank_index(self, rank: int) -> int:
        """Return the array index for an actual GEIM rank value."""
        matches = np.flatnonzero(self.ranks == rank)
        if matches.size == 0:
            raise ValueError(
                f"Rank {rank} is not available. Available ranks: "
                f"{self.ranks.tolist()}."
            )
        return int(matches[0])

    def field_index(self, field_path: str) -> int:
        """Return the array index for one field path."""
        try:
            return self.field_paths.index(field_path)
        except ValueError as exc:
            raise ValueError(
                f"Unknown field {field_path!r}. Available fields: "
                f"{self.field_paths}."
            ) from exc

    def snapshot_index(self, snapshot: int | str) -> int:
        """Resolve either a column number or a snapshot ID."""
        if isinstance(snapshot, int):
            if not 0 <= snapshot < len(self.snapshot_ids):
                raise IndexError(
                    f"Snapshot index {snapshot} is outside "
                    f"0..{len(self.snapshot_ids) - 1}."
                )
            return snapshot

        try:
            return self.snapshot_ids.index(snapshot)
        except ValueError as exc:
            raise ValueError(
                f"Unknown snapshot ID {snapshot!r}."
            ) from exc

    def field_samples(
        self,
        *,
        comparison: str,
        rank: int,
        snapshot: int | str,
        field_path: str,
        normalized: bool = False,
    ) -> np.ndarray:
        """Return ``(noise_level, realization)`` samples for one field.

        ``comparison="true"`` means noisy reconstruction minus the true state.

        ``comparison="reconstruction"`` means noisy reconstruction minus the
        noise-free GEIM reconstruction.
        """
        rank_index = self.rank_index(rank)
        snapshot_index = self.snapshot_index(snapshot)
        field_index = self.field_index(field_path)

        if comparison == "true":
            samples = self.field_true_errors[
                rank_index, :, snapshot_index, :, field_index
            ]
        elif comparison == "reconstruction":
            samples = self.field_reconstruction_errors[
                rank_index, :, snapshot_index, :, field_index
            ]
        else:
            raise ValueError(
                "comparison must be 'true' or 'reconstruction'."
            )

        if not normalized:
            return samples

        reference_norm = self.field_reference_norms[
            snapshot_index, field_index
        ]
        if reference_norm <= 0:
            raise ZeroDivisionError(
                f"Cannot normalize {field_path!r} at snapshot "
                f"{self.snapshot_ids[snapshot_index]!r}: reference norm is "
                f"{reference_norm}."
            )

        return samples / reference_norm

    def global_samples(
        self,
        *,
        comparison: str,
        rank: int,
        snapshot: int | str,
    ) -> np.ndarray:
        """Return global ``(noise_level, realization)`` error samples."""
        rank_index = self.rank_index(rank)
        snapshot_index = self.snapshot_index(snapshot)

        if comparison == "true":
            return self.global_true_errors[
                rank_index, :, snapshot_index, :
            ]
        if comparison == "reconstruction":
            return self.global_reconstruction_errors[
                rank_index, :, snapshot_index, :
            ]

        raise ValueError(
            "comparison must be 'true' or 'reconstruction'."
        )


class NoiseSensitivityAnalyzer:
    """Run the paper-style sensor-noise experiment using modern SensorFOAM.

    Args:
        reconstructor:
            A loaded ``GEIMReconstructor``.

        ranks:
            Actual rank values to analyze, for example ``[16, 32, 64]``.
            These are rank values, not array indices.

        noise_cases:
            Gaussian noise experiments. Each entry can be either a
            ``GaussianNoiseCase`` or a ``(mean, standard_deviation)`` tuple.
            Noise is added in the normalized GEIM sensor-measurement space.

        n_realizations:
            Number of independent noise realizations for each rank and sigma.

        norm:
            ``"weighted_l2"`` (paper norm) or ``"linf"`` for empirical errors.
            The theoretical P/trace/Lambda calculation always describes the
            weighted-L2 geometry used in the paper.

        seed:
            Seed for a local NumPy random generator.

    Notes:
        Noise is generated independently for each (rank, noise-case) pair and
        then reused for all testing snapshots. This reproduces the structure of
        the legacy experiment while allowing nonzero Gaussian means and avoiding
        global random-state mutation.
    """

    def __init__(
        self,
        reconstructor: GEIMReconstructorLike,
        *,
        ranks: Sequence[int],
        noise_cases: Sequence[
            GaussianNoiseCase | tuple[float, float]
        ],
        n_realizations: int,
        norm: str = "weighted_l2",
        seed: int = 0,
    ) -> None:
        self.reconstructor = reconstructor
        self.ranks = self._validate_ranks(ranks)
        (
            self.noise_means,
            self.noise_standard_deviations,
        ) = self._validate_noise_cases(noise_cases)

        if not isinstance(n_realizations, int) or n_realizations < 2:
            raise ValueError(
                "n_realizations must be an integer >= 2 so statistical "
                "uncertainties can be estimated."
            )
        self.n_realizations = n_realizations

        norm_key = str(norm).strip().lower()
        aliases = {
            "l2": "weighted_l2",
            "weighted_l2": "weighted_l2",
            "linf": "linf",
        }
        if norm_key not in aliases:
            raise ValueError(
                "norm must be 'weighted_l2' (or 'L2') or 'linf'."
            )
        self.norm = aliases[norm_key]

        self.seed = int(seed)

    def run(
        self,
        testing_result: dict[str, object],
    ) -> NoiseSensitivityResult:
        """Run the complete noise-sensitivity experiment.

        The implementation is field-blocked.  It never constructs a complete
        noisy state matrix for every realization.
        """
        self._validate_testing_result(testing_result)

        field_paths = list(testing_result["field_layout"])
        snapshot_ids = [
            str(snapshot_id)
            for snapshot_id in testing_result["snapshot_ids"]
        ]

        n_ranks = len(self.ranks)
        n_noise = len(self.noise_standard_deviations)
        n_snapshots = len(snapshot_ids)
        n_fields = len(field_paths)
        n_realizations = self.n_realizations

        shape_field = (
            n_ranks,
            n_noise,
            n_snapshots,
            n_realizations,
            n_fields,
        )
        shape_global = (
            n_ranks,
            n_noise,
            n_snapshots,
            n_realizations,
        )

        field_true_errors = np.empty(shape_field, dtype=float)
        field_reconstruction_errors = np.empty(
            shape_field, dtype=float
        )

        # These are accumulated from squared field-wise errors.  This exactly
        # matches the legacy global error definition:
        #     sqrt(sum(field_error**2)).
        global_true_squared = np.zeros(shape_global, dtype=float)
        global_reconstruction_squared = np.zeros(
            shape_global, dtype=float
        )

        field_reference_norms = np.empty(
            (n_snapshots, n_fields),
            dtype=float,
        )

        trace_by_field = np.empty((n_ranks, n_fields), dtype=float)
        lambda_by_field = np.empty((n_ranks, n_fields), dtype=float)

        global_trace = np.empty(n_ranks, dtype=float)
        global_lambda = np.empty(n_ranks, dtype=float)

        # For nonzero-mean Gaussian noise:
        #
        # E[||delta u||_M^2]
        #   = sigma^2 tr(P) + mu_vector.T P mu_vector.
        #
        # Here every sensor receives the same scalar mean, so
        # mu_vector = mean * 1 and the bias term is
        # mean^2 * (1.T P 1).
        bias_quadratic_by_field = np.empty(
            (n_ranks, n_fields),
            dtype=float,
        )
        global_bias_quadratic = np.empty(
            n_ranks,
            dtype=float,
        )

        theoretical_reconstruction_rms_by_field = np.empty(
            (n_ranks, n_noise, n_fields),
            dtype=float,
        )
        global_theoretical_reconstruction_rms = np.empty(
            (n_ranks, n_noise),
            dtype=float,
        )

        empirical_w_by_field = np.empty(
            (n_ranks, n_noise, n_fields),
            dtype=float,
        )
        global_empirical_w = np.empty(
            (n_ranks, n_noise),
            dtype=float,
        )

        max_rank = int(np.max(self.ranks))

        # The normalized noise-free GEIM measurements are independent of the
        # selected prefix rank.  Compute them once at the maximum requested
        # rank and later take prefixes.
        measurement_matrix = self._measurement_matrix(
            testing_result,
            rank=max_rank,
        )

        rng = np.random.default_rng(seed=self.seed)

        coefficient_matrix_by_rank: list[np.ndarray] = []
        noise_matrix_by_rank: list[list[np.ndarray]] = []
        delta_coefficients_by_rank: list[list[np.ndarray]] = []
        inverse_by_rank: list[np.ndarray] = []

        for rank in self.ranks:
            active_matrix = np.asarray(
                self.reconstructor.interpolation_matrix[:rank, :rank],
                dtype=float,
            )

            # ``solve(A, I)`` is numerically preferable to explicitly calling
            # ``inv(A)`` while producing the same inverse needed by the paper
            # operator formulas.
            inverse_matrix = np.linalg.solve(
                active_matrix,
                np.eye(rank, dtype=float),
            )
            inverse_by_rank.append(inverse_matrix)

            coefficients = np.linalg.solve(
                active_matrix,
                measurement_matrix[:rank, :],
            )
            coefficient_matrix_by_rank.append(coefficients)

            rank_noise_matrices: list[np.ndarray] = []
            rank_delta_coefficients: list[np.ndarray] = []

            for mean, sigma in zip(
                self.noise_means,
                self.noise_standard_deviations,
            ):
                noise_matrix = rng.normal(
                    loc=mean,
                    scale=sigma,
                    size=(rank, n_realizations),
                )
                rank_noise_matrices.append(noise_matrix)

                delta_coefficients = np.linalg.solve(
                    active_matrix,
                    noise_matrix,
                )
                rank_delta_coefficients.append(
                    delta_coefficients
                )

            noise_matrix_by_rank.append(rank_noise_matrices)
            delta_coefficients_by_rank.append(
                rank_delta_coefficients
            )

        # P_global can be assembled by summing each field's weighted Gram
        # contribution because the full mass matrix is block diagonal in the
        # row layout.
        global_gram_by_rank = [
            np.zeros((rank, rank), dtype=float)
            for rank in self.ranks
        ]

        h5py = self._require_h5py()

        with h5py.File(
            Path(self.reconstructor.model_path),
            "r",
        ) as model_file:
            basis_dataset = model_file["basis_matrix"]

            for field_index, field_path in enumerate(field_paths):
                layout = testing_result["field_layout"][field_path]
                start = int(layout["start"])
                stop = int(layout["stop"])

                true_field_matrix = np.asarray(
                    read_snapshot_matrix(
                        testing_result,
                        rows=slice(start, stop),
                        columns=slice(None),
                    ),
                    dtype=float,
                )
                if true_field_matrix.ndim == 1:
                    true_field_matrix = true_field_matrix[:, None]

                weights = np.asarray(
                    testing_result["volume_weights"][start:stop],
                    dtype=float,
                )

                field_reference_norms[:, field_index] = (
                    self._matrix_column_norms(
                        true_field_matrix,
                        weights,
                    )
                )

                for rank_index, rank in enumerate(self.ranks):
                    basis_field = np.asarray(
                        basis_dataset[start:stop, :rank],
                        dtype=float,
                    )

                    coefficients = coefficient_matrix_by_rank[
                        rank_index
                    ]
                    noise_free_field = basis_field @ coefficients
                    base_error = (
                        noise_free_field - true_field_matrix
                    )

                    weighted_gram = basis_field.T @ (
                        basis_field * weights[:, None]
                    )
                    global_gram_by_rank[
                        rank_index
                    ] += weighted_gram

                    inverse_matrix = inverse_by_rank[rank_index]
                    field_operator = (
                        inverse_matrix.T
                        @ weighted_gram
                        @ inverse_matrix
                    )

                    eigenvalues, eigenvectors = np.linalg.eigh(
                        field_operator
                    )
                    # Very small negative values can appear from floating-point
                    # roundoff in a theoretically positive-semidefinite matrix.
                    eigenvalues = np.maximum(eigenvalues, 0.0)

                    field_trace = float(
                        np.trace(field_operator)
                    )
                    trace_by_field[
                        rank_index, field_index
                    ] = field_trace

                    lambda_by_field[
                        rank_index, field_index
                    ] = float(np.sqrt(np.max(eigenvalues)))

                    ones = np.ones(rank, dtype=float)
                    field_bias_quadratic = float(
                        ones @ field_operator @ ones
                    )
                    field_bias_quadratic = max(
                        field_bias_quadratic,
                        0.0,
                    )
                    bias_quadratic_by_field[
                        rank_index, field_index
                    ] = field_bias_quadratic

                    for noise_index, (mean, sigma) in enumerate(
                        zip(
                            self.noise_means,
                            self.noise_standard_deviations,
                        )
                    ):
                        theoretical_reconstruction_rms_by_field[
                            rank_index,
                            noise_index,
                            field_index,
                        ] = np.sqrt(
                            sigma**2 * field_trace
                            + mean**2 * field_bias_quadratic
                        )
                        noise_matrix = noise_matrix_by_rank[
                            rank_index
                        ][noise_index]
                        delta_coefficients = (
                            delta_coefficients_by_rank[
                                rank_index
                            ][noise_index]
                        )

                        delta_field = (
                            basis_field @ delta_coefficients
                        )

                        reconstruction_error = (
                            self._matrix_column_norms(
                                delta_field,
                                weights,
                            )
                        )

                        # The noise matrix is reused for every snapshot, so the
                        # difference between the noisy and noise-free
                        # reconstructions is snapshot-independent.  Broadcast
                        # the same realization values across snapshot columns.
                        field_reconstruction_errors[
                            rank_index,
                            noise_index,
                            :,
                            :,
                            field_index,
                        ] = reconstruction_error[None, :]

                        for snapshot_index in range(n_snapshots):
                            true_difference = (
                                base_error[
                                    :, snapshot_index : snapshot_index + 1
                                ]
                                + delta_field
                            )

                            true_error = self._matrix_column_norms(
                                true_difference,
                                weights,
                            )

                            field_true_errors[
                                rank_index,
                                noise_index,
                                snapshot_index,
                                :,
                                field_index,
                            ] = true_error

                        # W describes amplification of the centered random
                        # component.  For nonzero-mean noise, remove the mean
                        # before standardizing by sigma.
                        centered_standardized_noise = (
                            noise_matrix - mean
                        ) / sigma
                        transformed_noise = (
                            eigenvectors.T
                            @ centered_standardized_noise
                        )
                        weighted_squared = np.sum(
                            transformed_noise**2
                            * eigenvalues[:, None],
                            axis=0,
                        )
                        empirical_w_by_field[
                            rank_index,
                            noise_index,
                            field_index,
                        ] = float(
                            np.sqrt(np.mean(weighted_squared))
                        )

        # Assemble global empirical errors from the field-wise norms.
        global_true_squared[:] = np.sum(
            field_true_errors**2,
            axis=-1,
        )
        global_reconstruction_squared[:] = np.sum(
            field_reconstruction_errors**2,
            axis=-1,
        )

        global_true_errors = np.sqrt(global_true_squared)
        global_reconstruction_errors = np.sqrt(
            global_reconstruction_squared
        )

        # Complete the global theoretical operator properties.
        for rank_index, rank in enumerate(self.ranks):
            inverse_matrix = inverse_by_rank[rank_index]
            global_operator = (
                inverse_matrix.T
                @ global_gram_by_rank[rank_index]
                @ inverse_matrix
            )

            eigenvalues, eigenvectors = np.linalg.eigh(
                global_operator
            )
            eigenvalues = np.maximum(eigenvalues, 0.0)

            current_global_trace = float(
                np.trace(global_operator)
            )
            global_trace[rank_index] = current_global_trace

            global_lambda[rank_index] = float(
                np.sqrt(np.max(eigenvalues))
            )

            ones = np.ones(rank, dtype=float)
            current_global_bias_quadratic = float(
                ones @ global_operator @ ones
            )
            current_global_bias_quadratic = max(
                current_global_bias_quadratic,
                0.0,
            )
            global_bias_quadratic[
                rank_index
            ] = current_global_bias_quadratic

            for noise_index, (mean, sigma) in enumerate(
                zip(
                    self.noise_means,
                    self.noise_standard_deviations,
                )
            ):
                global_theoretical_reconstruction_rms[
                    rank_index,
                    noise_index,
                ] = np.sqrt(
                    sigma**2 * current_global_trace
                    + mean**2
                    * current_global_bias_quadratic
                )
                noise_matrix = noise_matrix_by_rank[
                    rank_index
                ][noise_index]
                centered_standardized_noise = (
                    noise_matrix - mean
                ) / sigma
                transformed_noise = (
                    eigenvectors.T
                    @ centered_standardized_noise
                )
                weighted_squared = np.sum(
                    transformed_noise**2
                    * eigenvalues[:, None],
                    axis=0,
                )
                global_empirical_w[
                    rank_index, noise_index
                ] = float(
                    np.sqrt(np.mean(weighted_squared))
                )

        return NoiseSensitivityResult(
            ranks=self.ranks.copy(),
            noise_means=self.noise_means.copy(),
            noise_standard_deviations=(
                self.noise_standard_deviations.copy()
            ),
            snapshot_ids=snapshot_ids,
            field_paths=field_paths,
            n_realizations=n_realizations,
            norm=self.norm,
            seed=self.seed,
            field_true_errors=field_true_errors,
            field_reconstruction_errors=(
                field_reconstruction_errors
            ),
            global_true_errors=global_true_errors,
            global_reconstruction_errors=(
                global_reconstruction_errors
            ),
            field_reference_norms=field_reference_norms,
            trace_by_field=trace_by_field,
            lambda_by_field=lambda_by_field,
            global_trace=global_trace,
            global_lambda=global_lambda,
            bias_quadratic_by_field=(
                bias_quadratic_by_field
            ),
            global_bias_quadratic=global_bias_quadratic,
            theoretical_reconstruction_rms_by_field=(
                theoretical_reconstruction_rms_by_field
            ),
            global_theoretical_reconstruction_rms=(
                global_theoretical_reconstruction_rms
            ),
            empirical_w_by_field=empirical_w_by_field,
            global_empirical_w=global_empirical_w,
        )

    def _measurement_matrix(
        self,
        result: dict[str, object],
        *,
        rank: int,
    ) -> np.ndarray:
        """Evaluate normalized stored GEIM sensors for every testing snapshot.

        This reproduces the public reconstruction convention:
            measurement = sensor_functional(field) / scaling_factor

        The later noise is added *after* this normalization, exactly as in the
        legacy paper experiment.
        """
        n_snapshots = int(result["shape"][1])
        measurements = np.empty(
            (rank, n_snapshots),
            dtype=float,
        )

        field_cache: dict[str, np.ndarray] = {}

        for sensor_index in range(rank):
            field_path = self.reconstructor.sensor_field_paths[
                sensor_index
            ]
            layout = result["field_layout"][field_path]
            start = int(layout["start"])
            stop = int(layout["stop"])

            if field_path not in field_cache:
                values = np.asarray(
                    read_snapshot_matrix(
                        result,
                        rows=slice(start, stop),
                        columns=slice(None),
                    ),
                    dtype=float,
                )
                if values.ndim == 1:
                    values = values[:, None]
                field_cache[field_path] = values

            field_values = field_cache[field_path]

            local_index = int(
                self.reconstructor.sensor_local_indices[
                    sensor_index
                ]
            )
            sensor_type = self.reconstructor.sensor_types[
                sensor_index
            ]
            definition = self.reconstructor.sensor_definitions[
                field_path
            ]

            measurements[sensor_index, :] = (
                self._evaluate_sensor_all_snapshots(
                    field_values=field_values,
                    local_index=local_index,
                    layout=layout,
                    sensor_type=sensor_type,
                    result=result,
                    definition=definition,
                )
                / float(
                    self.reconstructor.scaling_factors[
                        sensor_index
                    ]
                )
            )

        return measurements

    @staticmethod
    def _evaluate_sensor_all_snapshots(
        *,
        field_values: np.ndarray,
        local_index: int,
        layout: dict[str, object],
        sensor_type: str,
        result: dict[str, object],
        definition: dict[str, object],
    ) -> np.ndarray:
        """Evaluate one stored sensor for all testing snapshots.

        This mirrors the sensor functional definitions used by modern GEIM:
        point, vector magnitude, and local volume average.
        """
        number_of_cells = int(layout["number_of_cells"])

        if sensor_type == "point":
            return field_values[local_index, :]

        if sensor_type == "vector_magnitude":
            if layout["field_type"] == "vector_magnitude":
                return field_values[local_index, :]

            return np.sqrt(
                field_values[local_index, :] ** 2
                + field_values[
                    local_index + number_of_cells, :
                ]
                ** 2
                + field_values[
                    local_index + 2 * number_of_cells, :
                ]
                ** 2
            )

        if sensor_type == "volume_average":
            region = layout["region"]
            centroids = np.asarray(
                result["mesh"][region]["centroids"],
                dtype=float,
            )
            volumes = np.asarray(
                result["mesh"][region]["volumes"],
                dtype=float,
            )
            radius = float(definition["radius"])

            neighborhood = (
                np.linalg.norm(
                    centroids - centroids[local_index],
                    axis=1,
                )
                < radius
            )
            total_volume = float(
                np.sum(volumes[neighborhood])
            )

            if total_volume <= 0:
                return field_values[local_index, :]

            return np.sum(
                field_values[neighborhood, :]
                * volumes[neighborhood, None],
                axis=0,
            ) / total_volume

        raise ValueError(
            f"Unsupported GEIM sensor type: {sensor_type!r}."
        )

    def _matrix_column_norms(
        self,
        values: np.ndarray,
        weights: np.ndarray,
    ) -> np.ndarray:
        """Return one norm for every column of ``values``."""
        if values.ndim != 2:
            raise ValueError(
                "values must be a 2-D array with rows=DOFs and "
                "columns=samples."
            )

        if self.norm == "weighted_l2":
            return np.sqrt(
                np.sum(
                    values**2 * weights[:, None],
                    axis=0,
                )
            )

        return np.max(np.abs(values), axis=0)

    def _validate_testing_result(
        self,
        result: dict[str, object],
    ) -> None:
        required_keys = {
            "storage",
            "shape",
            "snapshot_ids",
            "field_layout",
            "mesh",
            "volume_weights",
        }
        missing = required_keys.difference(result)
        if missing:
            raise ValueError(
                "testing_result is missing required keys: "
                f"{sorted(missing)}."
            )

        expected_layout = self.reconstructor.field_layout
        current_layout = result["field_layout"]

        if list(current_layout) != list(expected_layout):
            raise ValueError(
                "Testing field order does not match the GEIM model."
            )

        for field_path, expected in expected_layout.items():
            current = current_layout[field_path]
            for key in (
                "start",
                "stop",
                "field_type",
                "vector_mode",
                "number_of_cells",
            ):
                if current[key] != expected[key]:
                    raise ValueError(
                        f"Testing field {field_path!r} has "
                        f"incompatible {key!r}."
                    )

        rows = int(result["shape"][0])
        weights = np.asarray(result["volume_weights"])
        if weights.shape != (rows,):
            raise ValueError(
                "testing_result['volume_weights'] must contain one "
                "weight per matrix row."
            )

    def _validate_ranks(
        self,
        ranks: Sequence[int],
    ) -> np.ndarray:
        if len(ranks) == 0:
            raise ValueError("ranks must not be empty.")

        values = np.asarray(ranks, dtype=int)

        if np.any(values < 1):
            raise ValueError("Every rank must be >= 1.")
        if np.any(values > int(self.reconstructor.trained_rank)):
            raise ValueError(
                "Requested rank exceeds the trained GEIM rank "
                f"{self.reconstructor.trained_rank}."
            )
        if np.unique(values).size != values.size:
            raise ValueError("ranks must not contain duplicates.")

        return values

    @staticmethod
    def _validate_noise_cases(
        noise_cases: Sequence[
            GaussianNoiseCase | tuple[float, float]
        ],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Validate and unpack Gaussian ``(mean, sigma)`` cases."""
        if len(noise_cases) == 0:
            raise ValueError("noise_cases must not be empty.")

        means: list[float] = []
        standard_deviations: list[float] = []

        for index, case in enumerate(noise_cases):
            if isinstance(case, GaussianNoiseCase):
                mean = float(case.mean)
                sigma = float(case.standard_deviation)
            else:
                if len(case) != 2:
                    raise ValueError(
                        "Each noise case must contain exactly "
                        "(mean, standard_deviation)."
                    )
                mean = float(case[0])
                sigma = float(case[1])

            if not np.isfinite(mean):
                raise ValueError(
                    f"Noise mean at index {index} must be finite."
                )
            if not np.isfinite(sigma) or sigma <= 0:
                raise ValueError(
                    f"Noise standard deviation at index {index} "
                    "must be positive and finite."
                )

            means.append(mean)
            standard_deviations.append(sigma)

        means_array = np.asarray(means, dtype=float)
        sigma_array = np.asarray(
            standard_deviations,
            dtype=float,
        )

        # Identical mean/sigma cases would produce duplicate x locations and
        # duplicate experiments without adding information.
        pairs = np.column_stack(
            (means_array, sigma_array)
        )
        if np.unique(pairs, axis=0).shape[0] != len(pairs):
            raise ValueError(
                "noise_cases must not contain duplicate "
                "(mean, standard_deviation) pairs."
            )

        return means_array, sigma_array

    @staticmethod
    def _require_h5py() -> Any:
        try:
            import h5py
        except ImportError as exc:
            raise RuntimeError(
                "h5py is required for GEIM noise-sensitivity analysis."
            ) from exc
        return h5py
