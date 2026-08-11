"""Memory-safe Generalized Empirical Interpolation Method (GEIM).

GEIM reconstructs a complete simulation snapshot from a small number of
measurements.  SensorFOAM stores snapshots in a matrix with shape
``(degrees_of_freedom, snapshots)``: every column is a simulation state and
every row is a scalar value at a mesh cell.  During the offline phase,
:class:`GEIMTrainer` greedily selects residual snapshots as basis functions and
selects informative measurements.  During the online phase,
:class:`GEIMReconstructor` uses those measurements to reconstruct new columns.

Observable fields determine where sensors may be placed; all fields still occur
in every basis and reconstruction. Supported sensor types are point,
vector_magnitude, volume_average, and gaussian. Point sensors evaluate scalar
values, vector-magnitude sensors combine stored component blocks, volume-average
sensors form a local volume-weighted average, and Gaussian sensors form a
volume-weighted Gaussian average. True in every mask means an active, eligible
cell.

Two residual updates are available.  ``full_interpolation`` rebuilds every
training reconstruction after each selected basis, preserving the original
paper implementation.  ``hierarchical`` subtracts only the newly selected
basis from the current residual, preserving the standardized implementation.
Both use the same measurement and storage code.  Residuals and bases live in
HDF5 datasets, so an HDF5 training matrix is never converted into one giant
NumPy array.

Example:
    trainer = GEIMTrainer(rank=8, observable_fields=["p"])
    summary = trainer.fit(training_result, "geim_model.h5")
    reconstruction = GEIMReconstructor(summary["model_path"]).reconstruct(
        testing_result, rank=4, storage="same", output_path="rank_4.h5"
    )
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def _h5py() -> Any:
    """Import h5py only when GEIM needs disk-backed data.

    Keeping this import lazy allows users to import SensorFOAM metadata tools in
    environments where the optional runtime dependency has not yet been
    installed.
    """
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - installation configuration
        raise RuntimeError("h5py is required for GEIM training and reconstruction.") from exc
    return h5py


def _as_path(value: str | Path) -> Path:
    """Convert a user file path once, while preserving a useful Path return value."""
    return Path(value).expanduser()


def _evaluate_sensor_at_candidates(
    field_values: np.ndarray,
    candidate_indices: np.ndarray,
    field_layout_entry: dict[str, object],
    sensor_type: str,
    result: dict[str, object],
    sensor_definition: dict[str, object],
) -> np.ndarray:
    """Evaluate one supported sensor functional at every candidate cell."""
    number_of_cells = int(field_layout_entry["number_of_cells"])
    if sensor_type == "point":
        return field_values[candidate_indices]
    if sensor_type == "vector_magnitude":
        if field_layout_entry["field_type"] == "vector_magnitude":
            return field_values[candidate_indices]
        ux = field_values[candidate_indices]
        uy = field_values[candidate_indices + number_of_cells]
        uz = field_values[candidate_indices + 2 * number_of_cells]
        return np.sqrt(ux**2 + uy**2 + uz**2)

    region = field_layout_entry["region"]
    centroids = np.asarray(result["mesh"][region]["centroids"])
    volumes = np.asarray(result["mesh"][region]["volumes"])
    if sensor_type == "gaussian":
        gaussian_width = float(sensor_definition["sigma"])
        measurements = np.empty(candidate_indices.size, dtype=float)
        for position, local_cell_index in enumerate(candidate_indices):
            distances = np.linalg.norm(
                centroids - centroids[local_cell_index], axis=1
            )
            gaussian_weights = np.exp(
                -(distances**2) / (2.0 * gaussian_width**2)
            )
            weighted_volumes = gaussian_weights * volumes
            measurements[position] = np.sum(
                field_values * weighted_volumes
            ) / np.sum(weighted_volumes)
        return measurements

    radius = float(sensor_definition["radius"])
    measurements = np.empty(candidate_indices.size, dtype=float)
    for position, local_cell_index in enumerate(candidate_indices):
        distances = np.linalg.norm(centroids - centroids[local_cell_index], axis=1)
        neighborhood = distances < radius
        neighborhood_volumes = volumes[neighborhood]
        total_volume = np.sum(neighborhood_volumes)
        if total_volume <= 0:
            measurements[position] = field_values[local_cell_index]
        else:
            measurements[position] = np.sum(
                field_values[neighborhood] * neighborhood_volumes
            ) / total_volume
    return measurements


def _evaluate_sensor_at_one_cell(
    field_values: np.ndarray,
    local_cell_index: int,
    field_layout_entry: dict[str, object],
    sensor_type: str,
    result: dict[str, object],
    sensor_definition: dict[str, object],
) -> float:
    """Evaluate one stored sensor through the candidate evaluator.

    Delegation keeps training and reconstruction on the same sensor
    functional, including Gaussian evaluation.
    """
    measurement = _evaluate_sensor_at_candidates(
        field_values,
        np.asarray([local_cell_index], dtype=int),
        field_layout_entry,
        sensor_type,
        result,
        sensor_definition,
    )
    return float(measurement[0])


class GEIMTrainer:
    """Train a GEIM basis and point-like measurement model from snapshot results.

    The constructor only stores settings.  :meth:`fit` performs all numerical
    work and writes a self-contained HDF5 model.  It accepts the plain result
    dictionary returned by ``SnapshotMatrixBuilder``; it never relies on legacy
    snapshot-builder objects.

    Args:
        rank: Number of basis functions and measurements to select.
        observable_fields: Ordered field paths eligible for sensors.
        sensor_definitions: Optional per-field dictionaries with type equal to
            point, vector_magnitude, volume_average, or gaussian. A volume
            average needs a positive radius. Gaussian uses
            {"type": "gaussian", "sigma": positive_float} and evaluates
            m = sum(u_j w_j V_j) / sum(w_j V_j), where
            w_j = exp(-d_j**2 / (2 sigma**2)). Gaussian currently supports
            scalar and stored vector-magnitude fields, not raw vector components.
        norm: ``weighted_l2`` or ``linf`` for greedy field residual scores.
        residual_update: ``full_interpolation`` or ``hierarchical``.
        apply_active_mask_to_norm: Defaults to True. When True, effective active
            masks restrict both sensor placement and greedy observable-field
            norms. When False, masks restrict placement only.
        dead_radius: Optional positive distance excluding future candidates.
        dead_radius_scope: ``same_region`` or ``all_observable_fields``.
        row_chunk_size: Rows copied or reconstructed per disk operation.
        overwrite: Replace an existing model file when true.
    """

    def __init__(
        self,
        rank: int,
        observable_fields: list[str],
        sensor_definitions: dict[str, dict[str, object]] | None = None,
        norm: str = "weighted_l2",
        residual_update: str = "full_interpolation",
        apply_active_mask_to_norm: bool = True,
        dead_radius: float | None = None,
        dead_radius_scope: str = "same_region",
        row_chunk_size: int = 65_536,
        overwrite: bool = False,
        zero_tolerance: float = 1e-14,
    ) -> None:
        """Validate inexpensive GEIM configuration without reading snapshots."""
        if not isinstance(rank, int) or rank < 1:
            raise ValueError("rank must be a positive integer.")
        if not observable_fields:
            raise ValueError("observable_fields must contain at least one field path.")
        if len(set(observable_fields)) != len(observable_fields):
            raise ValueError("observable_fields must not contain duplicates.")
        if norm not in {"weighted_l2", "linf"}:
            raise ValueError("norm must be 'weighted_l2' or 'linf'.")
        if residual_update not in {"full_interpolation", "hierarchical"}:
            raise ValueError("residual_update must be 'full_interpolation' or 'hierarchical'.")
        if dead_radius is not None and (not math.isfinite(dead_radius) or dead_radius <= 0):
            raise ValueError("dead_radius must be finite and positive when supplied.")
        if dead_radius_scope not in {"same_region", "all_observable_fields"}:
            raise ValueError("dead_radius_scope must be 'same_region' or 'all_observable_fields'.")
        if not isinstance(row_chunk_size, int) or row_chunk_size < 1:
            raise ValueError("row_chunk_size must be a positive integer.")
        if zero_tolerance <= 0 or not math.isfinite(zero_tolerance):
            raise ValueError("zero_tolerance must be finite and positive.")
        self.rank = rank
        self.observable_fields = list(observable_fields)
        self.sensor_definitions = {name: dict(value) for name, value in (sensor_definitions or {}).items()}
        self.norm = norm
        self.residual_update = residual_update
        self.apply_active_mask_to_norm = apply_active_mask_to_norm
        self.dead_radius = dead_radius
        self.dead_radius_scope = dead_radius_scope
        self.row_chunk_size = row_chunk_size
        self.overwrite = overwrite
        self.zero_tolerance = float(zero_tolerance)

    def fit(
        self,
        training_result: dict[str, object],
        model_path: str | Path,
        candidate_indices_by_field: dict[str, np.ndarray] | None = None,
    ) -> dict[str, object]:
        """Run GEIM offline training and return small model metadata arrays.

        A temporary HDF5 residual matrix uses the same column-and-row chunked
        algorithm for NumPy and HDF5 inputs.  The permanent model retains bases,
        interpolation information, and sensor descriptions, but not residuals.
        """
        h5py = _h5py()
        self._validate_result(training_result, "training")
        number_of_rows, number_of_snapshots = training_result["shape"]
        if self.rank > number_of_snapshots:
            raise ValueError(
                f"rank {self.rank} exceeds {number_of_snapshots} training snapshots."
            )
        model_path = _as_path(model_path)
        # Path safety comes before ordinary output existence checks: an input
        # database is never a valid model destination, regardless of overwrite.
        resolved_model_path = model_path.resolve()
        resolved_training_path = None
        if training_result["storage"] == "hdf5":
            resolved_training_path = _as_path(training_result["hdf5_path"]).resolve()
            if resolved_model_path == resolved_training_path:
                raise ValueError(
                    "GEIM model_path cannot overwrite the training snapshot HDF5 file."
                )
        if model_path.exists() and not self.overwrite:
            raise FileExistsError(f"GEIM model already exists: {model_path}")
        model_path.parent.mkdir(parents=True, exist_ok=True)

        field_layout = training_result["field_layout"]
        assert isinstance(field_layout, dict)
        self._validate_observable_fields(field_layout)
        # Sensor field indices refer to this complete state ordering, not the
        # shorter observable_fields list.
        all_field_paths = list(field_layout)
        resolved_definitions = self._resolve_sensor_definitions(field_layout)
        working_candidates, working_masks = self._prepare_candidates(
            training_result, field_layout, candidate_indices_by_field
        )
        workspace_path = model_path.with_name(f"{model_path.name}.workspace.h5")
        resolved_workspace_path = workspace_path.resolve()
        if resolved_workspace_path == resolved_model_path or (
            resolved_training_path is not None
            and resolved_workspace_path == resolved_training_path
        ):
            raise ValueError("GEIM residual workspace path collides with a model or training input.")
        if workspace_path.exists():
            workspace_path.unlink()

        # The source matrix remains matrix-like: ndarray and h5py.Dataset share slices.
        source_file = None
        try:
            if training_result["storage"] == "hdf5":
                source_file = h5py.File(training_result["hdf5_path"], "r")
                source_matrix = source_file["data"]
            else:
                source_matrix = training_result["matrix"]
                assert isinstance(source_matrix, np.ndarray)

            with h5py.File(workspace_path, "w") as workspace, h5py.File(model_path, "w") as model_file:
                residuals = workspace.create_dataset(
                    "residuals",
                    shape=(number_of_rows, number_of_snapshots),
                    dtype=source_matrix.dtype,
                    chunks=(min(number_of_rows, self.row_chunk_size), 1),
                )
                self._copy_matrix(source_matrix, residuals, number_of_rows, number_of_snapshots)
                basis_matrix = model_file.create_dataset(
                    "basis_matrix",
                    shape=(number_of_rows, self.rank),
                    dtype=source_matrix.dtype,
                    chunks=(min(number_of_rows, self.row_chunk_size), 1),
                )
                interpolation_matrix = np.zeros((self.rank, self.rank), dtype=float)
                scaling_factors = np.empty(self.rank, dtype=float)
                sensor_field_indices = np.empty(self.rank, dtype=int)
                sensor_snapshot_indices = np.empty(self.rank, dtype=int)
                sensor_local_indices = np.empty(self.rank, dtype=int)
                sensor_coordinates = np.empty((self.rank, 3), dtype=float)
                sensor_field_paths: list[str] = []
                sensor_snapshot_ids: list[str] = []
                sensor_types: list[str] = []

                original_field_norms = self._norm_table(
                    source_matrix, training_result, field_layout, working_masks
                )
                if np.any(original_field_norms <= self.zero_tolerance):
                    field_index, snapshot_index = np.unravel_index(
                        np.argmin(original_field_norms), original_field_norms.shape
                    )
                    raise ValueError(
                        f"Original norm for field '{self.observable_fields[field_index]}' in snapshot "
                        f"'{training_result['snapshot_ids'][snapshot_index]}' is "
                        f"{original_field_norms[field_index, snapshot_index]:.3e}."
                    )

                for basis_index in range(self.rank):
                    # First scores are original norms; later scores are relative residual norms.
                    if basis_index == 0:
                        scores = original_field_norms
                    else:
                        residual_norms = self._norm_table(
                            residuals, training_result, field_layout, working_masks
                        )
                        scores = residual_norms / original_field_norms
                    observable_index, snapshot_index = np.unravel_index(np.argmax(scores), scores.shape)
                    field_path = self.observable_fields[observable_index]
                    layout = field_layout[field_path]
                    start, stop = int(layout["start"]), int(layout["stop"])

                    # A complete residual column is the new basis, copied without RAM matrix allocation.
                    self._copy_column(residuals, snapshot_index, basis_matrix, basis_index, number_of_rows)
                    basis_field_values = basis_matrix[start:stop, basis_index]
                    candidates = working_candidates[field_path]
                    if candidates.size == 0:
                        raise ValueError(
                            f"Candidate exhaustion for observable field '{field_path}' "
                            f"before GEIM basis {basis_index + 1}. This can occur "
                            "when the active mask is restrictive or the dead radius "
                            "removes all remaining candidate cells."
                        )
                    sensor_type = resolved_definitions[field_path]["type"]
                    measurements = _evaluate_sensor_at_candidates(
                        basis_field_values,
                        candidates,
                        layout,
                        sensor_type,
                        training_result,
                        resolved_definitions[field_path],
                    )
                    candidate_position = int(np.argmax(np.abs(measurements)))
                    local_index = int(candidates[candidate_position])
                    scaling = float(measurements[candidate_position])
                    if abs(scaling) <= self.zero_tolerance:
                        raise ValueError(
                            f"Sensor for field '{field_path}' has near-zero scaling factor {scaling:.3e}."
                        )

                    sensor_field_indices[basis_index] = all_field_paths.index(field_path)
                    sensor_snapshot_indices[basis_index] = snapshot_index
                    sensor_local_indices[basis_index] = local_index
                    sensor_field_paths.append(field_path)
                    sensor_snapshot_ids.append(str(training_result["snapshot_ids"][snapshot_index]))
                    sensor_types.append(sensor_type)
                    scaling_factors[basis_index] = scaling
                    region = layout["region"]
                    sensor_coordinates[basis_index] = training_result["mesh"][region]["centroids"][local_index]

                    self._update_interpolation_matrix(
                        interpolation_matrix, basis_matrix, basis_index, sensor_field_paths,
                        sensor_local_indices, sensor_types, scaling_factors, field_layout,
                        training_result, resolved_definitions
                    )
                    active_matrix = interpolation_matrix[: basis_index + 1, : basis_index + 1]
                    if not np.all(np.isfinite(active_matrix)):
                        raise ValueError("Interpolation matrix contains nonfinite values.")

                    if self.residual_update == "full_interpolation":
                        self._rebuild_full_residuals(
                            source_matrix, residuals, basis_matrix, active_matrix, basis_index,
                            sensor_field_paths, sensor_local_indices, sensor_types, scaling_factors,
                            field_layout, training_result, resolved_definitions, number_of_rows,
                            number_of_snapshots,
                        )
                    else:
                        self._update_hierarchical_residuals(
                            residuals, basis_matrix, basis_index, field_path, local_index, sensor_type,
                            scaling, layout, training_result, resolved_definitions[field_path],
                            number_of_rows, number_of_snapshots,
                        )
                    self._apply_dead_radius(
                        working_candidates, working_masks, field_layout, training_result,
                        field_path, sensor_coordinates[basis_index]
                    )
                    logger.info("GEIM basis %d/%d selected %s at cell %d.", basis_index + 1, self.rank, field_path, local_index)

                self._write_model(
                    model_file, training_result, field_layout, resolved_definitions, basis_matrix,
                    interpolation_matrix, scaling_factors, sensor_field_indices, sensor_snapshot_indices,
                    sensor_local_indices, sensor_coordinates, sensor_field_paths, sensor_snapshot_ids,
                    sensor_types,
                )
        finally:
            if source_file is not None:
                source_file.close()
            if workspace_path.exists():
                workspace_path.unlink()

        return {
            "model_path": model_path,
            "trained_rank": self.rank,
            "residual_update": self.residual_update,
            "observable_fields": list(self.observable_fields),
            "sensor_definitions": resolved_definitions,
            "sensor_field_indices": sensor_field_indices,
            "sensor_field_paths": sensor_field_paths,
            "sensor_snapshot_indices": sensor_snapshot_indices,
            "sensor_snapshot_ids": sensor_snapshot_ids,
            "sensor_local_indices": sensor_local_indices,
            "sensor_coordinates": sensor_coordinates,
            "sensor_types": sensor_types,
            "scaling_factors": scaling_factors,
            "interpolation_matrix": interpolation_matrix,
        }

    def _validate_result(self, result: dict[str, object], label: str) -> None:
        """Check the small result-dictionary contract GEIM actually consumes."""
        required = {
            "storage", "matrix", "hdf5_path", "shape", "snapshot_ids",
            "field_layout", "mesh", "volume_weights", "region_masks", "field_masks",
            "snapshot_mask",
        }
        missing = required - set(result)
        if missing:
            raise ValueError(f"{label} result is missing keys: {sorted(missing)}")
        if result["storage"] not in {"memory", "hdf5"}:
            raise ValueError(f"{label} result has invalid storage: {result['storage']!r}")

        rows, columns = result["shape"]
        if rows < 1 or columns < 1 or len(result["snapshot_ids"]) != columns:
            raise ValueError(f"{label} result has inconsistent matrix shape {result['shape']}.")

        if result["storage"] == "memory":
            matrix = result["matrix"]
            if not isinstance(matrix, np.ndarray) or matrix.shape != result["shape"]:
                raise ValueError(
                    f"{label} memory result must contain a NumPy matrix matching "
                    f"shape {result['shape']}."
                )
        else:
            hdf5_path = result["hdf5_path"]
            if hdf5_path is None or not _as_path(hdf5_path).is_file():
                raise ValueError(f"{label} HDF5 result has no readable hdf5_path.")
            with _h5py().File(hdf5_path, "r") as file:
                if "data" not in file:
                    raise ValueError(f"{label} HDF5 result does not contain /data.")
                if file["data"].shape != result["shape"]:
                    raise ValueError(
                        f"{label} HDF5 data has shape {file['data'].shape}; "
                        f"expected {result['shape']}."
                    )

        if np.asarray(result["volume_weights"]).shape != (rows,):
            raise ValueError(f"{label} volume_weights must have shape ({rows},).")
        if np.asarray(result["snapshot_mask"]).shape != (rows,):
            raise ValueError(f"{label} snapshot_mask must have shape ({rows},).")

        field_layout = result["field_layout"]
        mesh = result["mesh"]
        region_masks = result["region_masks"]
        for field_path in self.observable_fields:
            if field_path not in field_layout:
                continue
            entry = field_layout[field_path]
            region = entry["region"]
            number_of_cells = int(entry["number_of_cells"])
            if region not in region_masks:
                raise ValueError(f"{label} has no mask for field '{field_path}'.")
            if np.asarray(region_masks[region]).shape != (number_of_cells,):
                raise ValueError(
                    f"{label} region mask for field '{field_path}' must have shape "
                    f"({number_of_cells},)."
                )
            if field_path not in result["field_masks"] or np.asarray(
                result["field_masks"][field_path]
            ).shape != (number_of_cells,):
                raise ValueError(
                    f"{label} field mask for '{field_path}' must have shape "
                    f"({number_of_cells},)."
                )
            if region not in mesh:
                raise ValueError(f"{label} has no mesh for field '{field_path}'.")
            if np.asarray(mesh[region]["centroids"]).shape != (number_of_cells, 3):
                raise ValueError(
                    f"{label} centroids for field '{field_path}' must have shape "
                    f"({number_of_cells}, 3)."
                )
            if np.asarray(mesh[region]["volumes"]).shape != (number_of_cells,):
                raise ValueError(
                    f"{label} volumes for field '{field_path}' must have shape "
                    f"({number_of_cells},)."
                )

    def _validate_observable_fields(self, layout: dict[str, dict[str, object]]) -> None:
        """Ensure every ordered observable field exists in the state layout."""
        missing = [field for field in self.observable_fields if field not in layout]
        if missing:
            raise ValueError(f"Observable fields are absent from the matrix layout: {missing}")

    def _resolve_sensor_definitions(self, layout: dict[str, dict[str, object]]) -> dict[str, dict[str, object]]:
        """Infer or validate plain sensor dictionaries against stored field types."""
        definitions: dict[str, dict[str, object]] = {}
        for field_path in self.observable_fields:
            field_type = layout[field_path]["field_type"]
            definition = dict(self.sensor_definitions.get(field_path, {}))
            sensor_type = definition.get("type")
            if sensor_type is None:
                sensor_type = "vector_magnitude" if field_type == "vector_components" else "point"
            if sensor_type not in {"point", "vector_magnitude", "volume_average", "gaussian"}:
                raise ValueError(f"Sensor type for '{field_path}' is invalid: {sensor_type!r}")
            if sensor_type == "point" and field_type == "vector_components":
                raise ValueError(f"Point sensor for '{field_path}' cannot evaluate full vector components.")
            if sensor_type == "vector_magnitude" and field_type not in {"vector_components", "vector_magnitude"}:
                raise ValueError(f"Vector-magnitude sensor for '{field_path}' requires a vector field.")
            if sensor_type == "volume_average":
                radius = definition.get("radius")
                if field_type not in {"scalar", "vector_magnitude"} or not isinstance(radius, (int, float)) or not math.isfinite(radius) or radius <= 0:
                    raise ValueError(f"Volume-average sensor for '{field_path}' needs a scalar/magnitude field and positive radius.")
            if sensor_type == "gaussian":
                sigma = definition.get("sigma")
                if field_type not in {"scalar", "vector_magnitude"} or not isinstance(sigma, (int, float)) or not math.isfinite(sigma) or sigma <= 0:
                    raise ValueError(f"Gaussian sensor for '{field_path}' needs a scalar/magnitude field and positive finite sigma.")
            definitions[field_path] = {"type": sensor_type, **definition}
        unknown = set(self.sensor_definitions) - set(self.observable_fields)
        if unknown:
            raise ValueError(f"sensor_definitions has non-observable fields: {sorted(unknown)}")
        return definitions

    def _prepare_candidates(self, result: dict[str, object], layout: dict[str, dict[str, object]], supplied: dict[str, np.ndarray] | None) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Build candidates from copied masks keyed by field path.

        Fields sharing a region can still have different sensing domains.
        Every temporary mask is the effective region-and-field intersection,
        so dead-radius updates never mutate builder metadata.
        """
        candidates: dict[str, np.ndarray] = {}
        masks: dict[str, np.ndarray] = {}
        supplied = supplied or {}
        unknown = set(supplied) - set(self.observable_fields)
        if unknown:
            raise ValueError(f"Candidate indices supplied for non-observable fields: {sorted(unknown)}")
        for field_path in self.observable_fields:
            entry = layout[field_path]
            region = entry["region"]
            number_of_cells = int(entry["number_of_cells"])
            masks[field_path] = (
                np.asarray(result["region_masks"][region], dtype=bool)
                & np.asarray(result["field_masks"][field_path], dtype=bool)
            ).copy()
            if field_path in supplied:
                values = np.asarray(supplied[field_path])
                if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer):
                    raise ValueError(f"Candidate indices for '{field_path}' must be a one-dimensional integer array.")
                if len(np.unique(values)) != len(values) or np.any(values < 0) or np.any(values >= number_of_cells):
                    raise ValueError(f"Candidate indices for '{field_path}' contain duplicates or out-of-range cells.")
                values = values[masks[field_path][values]]
            else:
                values = np.flatnonzero(masks[field_path])
            if values.size == 0:
                raise ValueError(f"Observable field '{field_path}' has no active candidate cells.")
            candidates[field_path] = values.astype(int, copy=False)
        return candidates, masks

    def _copy_matrix(self, source: Any, target: Any, rows: int, columns: int) -> None:
        """Copy a matrix by columns and row chunks without full-matrix conversion."""
        for column in range(columns):
            for start in range(0, rows, self.row_chunk_size):
                stop = min(start + self.row_chunk_size, rows)
                target[start:stop, column] = source[start:stop, column]

    def _copy_column(self, source: Any, source_column: int, target: Any, target_column: int, rows: int) -> None:
        """Copy one basis column in chunks to keep the largest array bounded."""
        for start in range(0, rows, self.row_chunk_size):
            stop = min(start + self.row_chunk_size, rows)
            target[start:stop, target_column] = source[start:stop, source_column]

    def _norm_table(
        self,
        matrix: Any,
        result: dict[str, object],
        layout: dict[str, dict[str, object]],
        masks: dict[str, np.ndarray],
    ) -> np.ndarray:
        """Calculate observable-field norms for every snapshot column.

        The returned array has shape
        (number_of_observable_fields, number_of_training_snapshots). Each entry
        measures one field segment from one snapshot column.
        """
        number_of_snapshots = result["shape"][1]
        norms = np.empty(
            (len(self.observable_fields), number_of_snapshots),
            dtype=float,
        )
        for field_index, field_path in enumerate(self.observable_fields):
            field = layout[field_path]
            start, stop = int(field["start"]), int(field["stop"])
            weights = np.asarray(result["volume_weights"])[start:stop]
            active = masks[field_path]
            if field["field_type"] == "vector_components":
                active = np.tile(active, 3)
            # No active cells means no active physical domain.  Assign zero
            # instead of asking NumPy to reduce an empty array, especially for Linf.
            if self.apply_active_mask_to_norm and not np.any(active):
                norms[field_index, :] = 0.0
                continue

            for snapshot_index in range(number_of_snapshots):
                values = np.asarray(matrix[start:stop, snapshot_index])
                if self.apply_active_mask_to_norm:
                    values = values[active]
                    weights_used = weights[active]
                else:
                    weights_used = weights

                if self.norm == "weighted_l2":
                    # Large finite-volume cells represent more physical space, so
                    # their squared field values contribute proportionally more.
                    squared_values = values**2
                    weighted_squared_values = squared_values * weights_used
                    sum_of_weighted_squares = np.sum(weighted_squared_values)
                    norm_value = np.sqrt(sum_of_weighted_squares)
                else:
                    # Linf is the largest absolute value, not an integrated
                    # quantity, so cell volumes are intentionally not used.
                    norm_value = np.max(np.abs(values))

                norms[field_index, snapshot_index] = norm_value
        return norms


    def _update_interpolation_matrix(self, interpolation: np.ndarray, basis: Any, basis_index: int, field_paths: list[str], local_indices: np.ndarray, sensor_types: list[str], scalings: np.ndarray, layout: dict[str, dict[str, object]], result: dict[str, object], definitions: dict[str, dict[str, object]]) -> None:
        """Fill interpolation[i, j] = sensor_i(basis_j) / scaling_factor_i.

        Row i is one selected sensor and column j is one basis. Full
        interpolation evaluates the new row and column. Hierarchical residual
        bases already vanish at previous sensors, so it fills only the new row
        and leaves a lower-triangular active system.
        """
        rows = range(basis_index + 1) if self.residual_update == "full_interpolation" else [basis_index]
        for row in rows:
            columns = (
                range(basis_index + 1)
                if self.residual_update == "hierarchical" or row == basis_index
                else [basis_index]
            )
            for column in columns:
                field_path = field_paths[row]
                info = layout[field_path]
                values = np.asarray(basis[int(info["start"]):int(info["stop"]), column])
                interpolation[row, column] = _evaluate_sensor_at_one_cell(
                    values, int(local_indices[row]), info, sensor_types[row],
                    result, definitions[field_path],
                ) / scalings[row]

    def _measurement_vector(self, matrix: Any, snapshot_index: int, basis_index: int, field_paths: list[str], local_indices: np.ndarray, sensor_types: list[str], scalings: np.ndarray, layout: dict[str, dict[str, object]], result: dict[str, object], definitions: dict[str, dict[str, object]]) -> np.ndarray:
        """Form normalized GEIM measurements for one original or residual column."""
        measurements = np.empty(basis_index + 1, dtype=float)
        for sensor_index in range(basis_index + 1):
            path = field_paths[sensor_index]
            info = layout[path]
            values = np.asarray(matrix[int(info["start"]):int(info["stop"]), snapshot_index])
            measurements[sensor_index] = _evaluate_sensor_at_one_cell(
                values, int(local_indices[sensor_index]), info,
                sensor_types[sensor_index], result, definitions[path],
            ) / scalings[sensor_index]
        return measurements

    def _rebuild_full_residuals(self, source: Any, residuals: Any, basis: Any, interpolation: np.ndarray, basis_index: int, field_paths: list[str], local_indices: np.ndarray, sensor_types: list[str], scalings: np.ndarray, layout: dict[str, dict[str, object]], result: dict[str, object], definitions: dict[str, dict[str, object]], rows: int, columns: int) -> None:
        """Rebuild full residuals as original snapshots minus reconstructions.

        Each selected sensor is applied to an original training snapshot to form
        the right-hand side. Solving the interpolation system gives basis
        coefficients, whose full-state reconstruction is subtracted. Direct
        solve is preferred to forming a numerical matrix inverse.
        """
        for snapshot_index in range(columns):
            measurements = self._measurement_vector(
                source, snapshot_index, basis_index, field_paths, local_indices,
                sensor_types, scalings, layout, result, definitions,
            )
            coefficients = np.linalg.solve(interpolation, measurements)
            for start in range(0, rows, self.row_chunk_size):
                stop = min(start + self.row_chunk_size, rows)
                residuals[start:stop, snapshot_index] = source[start:stop, snapshot_index] - basis[start:stop, : basis_index + 1] @ coefficients

    def _update_hierarchical_residuals(
        self,
        residuals: Any,
        basis: Any,
        basis_index: int,
        field_path: str,
        sensor_local_index: int,
        sensor_type: str,
        scaling_factor: float,
        field_layout_entry: dict[str, object],
        training_result: dict[str, object],
        sensor_definition: dict[str, object],
        number_of_rows: int,
        number_of_snapshots: int,
    ) -> None:
        """Subtract the newest basis from each current hierarchical residual.

        The recurrence is R_m(f) = R_(m-1)(f) - c_m(f) q_m, with
        c_m(f) equal to the selected sensor on the current residual divided by
        the selected basis scaling factor. Only this new basis is subtracted;
        earlier hierarchical contributions are already present in the residual.
        """
        field_start = int(field_layout_entry["start"])
        field_stop = int(field_layout_entry["stop"])
        for snapshot_index in range(number_of_snapshots):
            field_residual = np.asarray(
                residuals[field_start:field_stop, snapshot_index]
            )
            coefficient = _evaluate_sensor_at_one_cell(
                field_residual,
                sensor_local_index,
                field_layout_entry,
                sensor_type,
                training_result,
                sensor_definition,
            ) / scaling_factor
            for start in range(0, number_of_rows, self.row_chunk_size):
                stop = min(start + self.row_chunk_size, number_of_rows)
                residuals[start:stop, snapshot_index] -= (
                    coefficient * basis[start:stop, basis_index]
                )

    def _apply_dead_radius(self, candidates: dict[str, np.ndarray], masks: dict[str, np.ndarray], layout: dict[str, dict[str, object]], result: dict[str, object], selected_path: str, coordinate: np.ndarray) -> None:
        """Remove candidates near a new sensor without changing matrix values."""
        if self.dead_radius is None:
            return
        selected_region = layout[selected_path]["region"]
        for path in self.observable_fields:
            region = layout[path]["region"]
            if self.dead_radius_scope == "same_region" and region != selected_region:
                continue
            centroids = np.asarray(result["mesh"][region]["centroids"])
            keep = np.linalg.norm(centroids[candidates[path]] - coordinate, axis=1) > self.dead_radius
            candidates[path] = candidates[path][keep]
            if self.apply_active_mask_to_norm:
                masks[path] &= np.linalg.norm(centroids - coordinate, axis=1) > self.dead_radius

    def _write_model(self, file: Any, result: dict[str, object], layout: dict[str, dict[str, object]], definitions: dict[str, dict[str, object]], basis: Any, interpolation: np.ndarray, scalings: np.ndarray, field_indices: np.ndarray, snapshot_indices: np.ndarray, local_indices: np.ndarray, coordinates: np.ndarray, field_paths: list[str], snapshot_ids: list[str], sensor_types: list[str]) -> None:
        """Store portable GEIM metadata and arrays in the open permanent model file."""
        attributes = {
            "algorithm_name": "SensorFOAM GEIM", "format_version": "1", "trained_rank": self.rank,
            "number_of_degrees_of_freedom": result["shape"][0], "number_of_training_snapshots": result["shape"][1],
            "matrix_orientation": "degrees_of_freedom_by_snapshots", "norm": self.norm,
            "residual_update": self.residual_update, "apply_active_mask_to_norm": self.apply_active_mask_to_norm,
            "dead_radius": -1.0 if self.dead_radius is None else self.dead_radius, "dead_radius_scope": self.dead_radius_scope,
            "zero_tolerance": self.zero_tolerance, "active_mask_meaning": "True means active or eligible",
            "sensor_field_indices_meaning": "index into the complete field_layout ordering",
            "field_layout_json": json.dumps(layout), "observable_fields_json": json.dumps(self.observable_fields),
            "all_field_paths_json": json.dumps(list(layout)), "sensor_definitions_json": json.dumps(definitions),
            "training_snapshot_ids_json": json.dumps(result["snapshot_ids"]),
        }
        for key, value in attributes.items():
            file.attrs[key] = value
        h5py = _h5py()
        for name, values in {"interpolation_matrix": interpolation, "scaling_factors": scalings, "sensor_field_indices": field_indices, "sensor_snapshot_indices": snapshot_indices, "sensor_local_indices": local_indices, "sensor_coordinates": coordinates}.items():
            file.create_dataset(name, data=values)
        # These are initial effective masks, saved before temporary dead-radius
        # pruning, so the model records its reproducible training domain.
        file.attrs["training_field_masks_meaning"] = (
            "Initial effective observable-field masks before GEIM dead-radius pruning"
        )
        masks_group = file.create_group("training_field_masks")
        for index, field_path in enumerate(self.observable_fields):
            entry = layout[field_path]
            effective_mask = (
                np.asarray(result["region_masks"][entry["region"]], dtype=bool)
                & np.asarray(result["field_masks"][field_path], dtype=bool)
            )
            dataset = masks_group.create_dataset(f"field_{index:03d}", data=effective_mask)
            dataset.attrs["field_path"] = field_path
            dataset.attrs["region"] = "" if entry["region"] is None else entry["region"]
        text_dtype = h5py.string_dtype()
        for name, values in {"sensor_field_paths": field_paths, "sensor_snapshot_ids": snapshot_ids, "sensor_types": sensor_types}.items():
            file.create_dataset(name, data=np.asarray(values, dtype=text_dtype))


class GEIMReconstructor:
    """Load a trained GEIM model and reconstruct testing snapshot columns.

    Construction reads only small metadata and sensor arrays.  The large basis
    remains in the HDF5 model and is read by row chunks during :meth:`reconstruct`.
    """

    def __init__(self, model_path: str | Path) -> None:
        """Open small model metadata without reconstructing any snapshot."""
        h5py = _h5py()
        self.model_path = _as_path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"GEIM model does not exist: {self.model_path}")
        with h5py.File(self.model_path, "r") as file:
            self.trained_rank = int(file.attrs["trained_rank"])
            self.field_layout = json.loads(file.attrs["field_layout_json"])
            self.sensor_definitions = json.loads(file.attrs["sensor_definitions_json"])
            self.sensor_field_paths = [item.decode() if isinstance(item, bytes) else str(item) for item in file["sensor_field_paths"][:]]
            self.sensor_local_indices = file["sensor_local_indices"][:]
            self.sensor_types = [item.decode() if isinstance(item, bytes) else str(item) for item in file["sensor_types"][:]]
            self.scaling_factors = file["scaling_factors"][:]
            self.interpolation_matrix = file["interpolation_matrix"][:]
            self.row_chunk_size = file["basis_matrix"].chunks[0]

    def reconstruct(self, testing_result: dict[str, object], rank: int, storage: str = "same", output_path: str | Path | None = None, overwrite: bool = False) -> dict[str, object]:
        """Reconstruct every testing snapshot with fixed GEIM choices.

        Offline training has already selected the sensor locations and types,
        basis functions, scaling factors, and interpolation matrix. The online
        phase does not search for new sensors. For each testing snapshot column,
        this method evaluates the stored sensors, normalizes by the stored
        scaling factors, solves the GEIM interpolation system for coefficients,
        and combines the stored basis functions into a complete state.

        Offline phase: training snapshots choose sensors and basis functions.
        Online phase: those choices stay fixed while previously unseen testing
        snapshots provide measurements only. The requested rank uses the first
        rank sensors, scaling factors, interpolation rows and columns, and
        basis functions. It must be between one and trained_rank.

        Args:
            testing_result: SnapshotMatrixBuilder testing-result dictionary.
            rank: Number of leading trained GEIM terms to use.
            storage: same uses testing storage; memory returns a NumPy matrix;
                hdf5 writes a data dataset with orientation
                (degrees_of_freedom, snapshots).
            output_path: Required destination when storage is hdf5.
            overwrite: Allows replacement of an existing reconstruction output.

        The HDF5 testing database and trained GEIM model are inputs. A separate
        reconstruction file is the output. HDF5 write mode truncates a file
        immediately, so output_path cannot be either input path even when
        overwrite is true. Solving the interpolation system directly is more
        reliable than explicitly calculating a matrix inverse.

        Returns:
            A plain dictionary containing storage, matrix for memory output,
            hdf5_path for HDF5 output, shape, snapshot_ids, rank, and model_path.

        Raises:
            ValueError: Invalid rank or storage, incompatible testing metadata,
                or an output path that collides with an input.
            FileExistsError: A legitimate reconstruction output already exists
                while overwrite is false.
        """
        h5py = _h5py()
        if not 1 <= rank <= self.trained_rank:
            raise ValueError(f"rank must be between 1 and trained rank {self.trained_rank}.")
        if storage not in {"same", "memory", "hdf5"}:
            raise ValueError("storage must be 'same', 'memory', or 'hdf5'.")
        self._validate_testing_result(testing_result)
        selected_storage = testing_result["storage"] if storage == "same" else storage
        rows, columns = testing_result["shape"]
        if selected_storage == "hdf5":
            if output_path is None:
                raise ValueError("output_path is required for HDF5 reconstruction.")
            destination = _as_path(output_path)
            # Different spellings can resolve to the same file.  HDF5 mode w
            # truncates immediately, so neither model nor testing input is safe
            # as a reconstruction destination, even with overwrite=True.
            resolved_destination = destination.resolve()
            if resolved_destination == self.model_path.resolve():
                raise ValueError(
                    "Reconstruction output_path cannot be the trained GEIM model file."
                )
            if testing_result["storage"] == "hdf5" and resolved_destination == _as_path(
                testing_result["hdf5_path"]
            ).resolve():
                raise ValueError(
                    "Reconstruction output_path cannot overwrite the testing snapshot HDF5 file."
                )
            if destination.exists() and not overwrite:
                raise FileExistsError(f"Reconstruction output already exists: {destination}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            output_file = h5py.File(destination, "w")
            output_matrix = output_file.create_dataset("data", shape=(rows, columns), dtype=float, chunks=(min(rows, self.row_chunk_size), 1))
        else:
            destination = None
            output_file = None
            output_matrix = np.empty((rows, columns), dtype=float)
        source_file = h5py.File(testing_result["hdf5_path"], "r") if testing_result["storage"] == "hdf5" else None
        source = source_file["data"] if source_file is not None else testing_result["matrix"]
        try:
            with h5py.File(self.model_path, "r") as model:
                basis = model["basis_matrix"]
                for column in range(columns):
                    measurements = self._measure_column(source, column, rank, testing_result)
                    coefficients = np.linalg.solve(self.interpolation_matrix[:rank, :rank], measurements)
                    for start in range(0, rows, self.row_chunk_size):
                        stop = min(start + self.row_chunk_size, rows)
                        output_matrix[start:stop, column] = basis[start:stop, :rank] @ coefficients
        finally:
            if source_file is not None:
                source_file.close()
            if output_file is not None:
                output_file.close()
        return {"storage": selected_storage, "matrix": output_matrix if selected_storage == "memory" else None, "hdf5_path": destination, "shape": (rows, columns), "snapshot_ids": testing_result["snapshot_ids"], "rank": rank, "model_path": self.model_path}

    def _validate_testing_result(self, result: dict[str, object]) -> None:
        """Check row count, field layout, and mesh cell counts against model metadata."""
        if result["shape"][0] != int(max(item["stop"] for item in self.field_layout.values())):
            raise ValueError("Testing result row count does not match the GEIM model.")
        layout = result["field_layout"]
        if list(layout) != list(self.field_layout):
            raise ValueError("Testing field order does not match the GEIM model.")
        for path, expected in self.field_layout.items():
            current = layout[path]
            for key in ("start", "stop", "field_type", "vector_mode", "number_of_cells"):
                if current[key] != expected[key]:
                    raise ValueError(f"Testing field '{path}' has incompatible {key}.")
        for field_path in set(self.sensor_field_paths):
            current = layout[field_path]
            region = current["region"]
            number_of_cells = int(current["number_of_cells"])
            if region not in result["mesh"]:
                raise ValueError(f"Testing mesh has no region for sensor field '{field_path}'.")
            mesh = result["mesh"][region]
            if np.asarray(mesh["centroids"]).shape != (number_of_cells, 3):
                raise ValueError(
                    f"Testing mesh centroids for sensor field '{field_path}' "
                    f"must have shape ({number_of_cells}, 3)."
                )
            if np.asarray(mesh["volumes"]).shape != (number_of_cells,):
                raise ValueError(
                    f"Testing mesh volumes for sensor field '{field_path}' "
                    f"must have shape ({number_of_cells},)."
                )

    def _measure_column(self, matrix: Any, column: int, rank: int, result: dict[str, object]) -> np.ndarray:
        """Evaluate stored sensors for one testing column and normalize measurements."""
        measurements = np.empty(rank, dtype=float)
        for index in range(rank):
            path = self.sensor_field_paths[index]
            layout = result["field_layout"][path]
            values = np.asarray(matrix[int(layout["start"]):int(layout["stop"]), column])
            measurements[index] = _evaluate_sensor_at_one_cell(
                values, int(self.sensor_local_indices[index]), layout,
                self.sensor_types[index], result, self.sensor_definitions[path],
            ) / self.scaling_factors[index]
        return measurements
