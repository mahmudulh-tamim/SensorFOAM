"""Memory-safe Generalized Empirical Interpolation Method (GEIM).

GEIM reconstructs a complete simulation snapshot from a small number of
measurements.  SensorFOAM stores snapshots in a matrix with shape
``(degrees_of_freedom, snapshots)``: every column is a simulation state and
every row is a scalar value at a mesh cell.  During the offline phase,
:class:`GEIMTrainer` greedily selects residual snapshots as basis functions and
selects informative measurements.  During the online phase,
:class:`GEIMReconstructor` uses those measurements to reconstruct new columns.

Sensor definitions follow :class:`sensorfoam.Sensor`. Only observable fields
supply readings. Every field participates in the reconstruction. Training
subtracts the contribution of each new basis from the current residuals.
The residual and basis matrices stay on disk.

Example:
    trainer = GEIMTrainer(rank=8, observable_fields=["p"])
    summary = trainer.fit(training_result, "geim_model.h5")
    reconstruction = GEIMReconstructor(summary["model_path"]).reconstruct(
        testing_result, rank=4, storage="same", output_path="rank_4.h5"
    )
"""

from __future__ import annotations

from contextlib import nullcontext
import json
import logging
import math
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from ._numerics import check_interpolation
from .sensors import Sensor, make_sensors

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


class GEIMTrainer:
    """Learn a GEIM basis and sensor locations from a snapshot builder result.

    The constructor stores settings. The fit method selects sensors, computes
    the basis and writes the model to HDF5.

    Args:
        rank: Number of basis functions and measurements to select.
        observable_fields: Ordered field paths eligible for sensors.
        sensor_definitions: One optional Sensor definition per observable field.
            For example, {"T": {"type": "gaussian", "sigma": 0.05}}.
        norm: ``weighted_l2`` or ``linf`` for greedy field residual scores.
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
        apply_active_mask_to_norm: bool = True,
        dead_radius: float | None = None,
        dead_radius_scope: str = "same_region",
        row_chunk_size: int = 65_536,
        overwrite: bool = False,
        zero_tolerance: float = 1e-14,
    ) -> None:
        """Validate inexpensive GEIM configuration without reading snapshots."""
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
            raise ValueError("rank must be a positive integer.")
        if not observable_fields:
            raise ValueError("observable_fields must contain at least one field path.")
        if len(set(observable_fields)) != len(observable_fields):
            raise ValueError("observable_fields must not contain duplicates.")
        if norm not in {"weighted_l2", "linf"}:
            raise ValueError("norm must be 'weighted_l2' or 'linf'.")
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
        sensors = make_sensors(training_result, self.observable_fields, self.sensor_definitions)
        if any(sensor.field_type == "vector_components" for sensor in sensors.values()):
            warnings.warn(
                "Magnitude of raw components is nonlinear. GEIM interpolation and "
                "noise propagation assume linear measurements. Store speed with "
                "vector_mode='magnitude' before training for a linear model.",
                RuntimeWarning,
                stacklevel=2,
            )
        resolved_definitions = {field: sensor.definition for field, sensor in sensors.items()}
        working_candidates, working_masks = self._prepare_candidates(
            training_result, field_layout, candidate_indices_by_field
        )
        # Keep the previous model intact if a later sensor fails. Only publish
        # the completed HDF5 file after all numerical checks have passed.
        on_disk = training_result["storage"] == "hdf5"
        source = h5py.File(training_result["hdf5_path"], "r") if on_disk else nullcontext()
        with source as file, TemporaryDirectory(dir=model_path.parent) as directory:
            source_matrix = file["data"] if on_disk else training_result["matrix"]
            workspace_path = Path(directory) / "residuals.h5"
            staged_model = Path(directory) / "model.h5"
            with h5py.File(workspace_path, "w") as workspace, h5py.File(staged_model, "w") as model_file:
                # Accumulate residuals in double precision even for float32 input.
                residuals = workspace.create_dataset(
                    "residuals",
                    shape=(number_of_rows, number_of_snapshots),
                    dtype=np.float64,
                    chunks=(min(number_of_rows, self.row_chunk_size), 1),
                )
                self._copy_matrix(source_matrix, residuals, number_of_rows, number_of_snapshots)
                basis_matrix = model_file.create_dataset(
                    "basis_matrix",
                    shape=(number_of_rows, self.rank),
                    dtype=np.float64,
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
                    residuals, training_result, field_layout, working_masks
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
                        scores = original_field_norms.copy()
                    else:
                        residual_norms = self._norm_table(
                            residuals, training_result, field_layout, working_masks
                        )
                        scores = residual_norms / original_field_norms
                    # A dead radius may exhaust one field while others remain usable.
                    for i, field in enumerate(self.observable_fields):
                        if working_candidates[field].size == 0:
                            scores[i] = -np.inf
                    if np.all(scores == -np.inf):
                        raise ValueError(f"Candidate exhaustion before GEIM basis {basis_index + 1}.")
                    observable_index, snapshot_index = np.unravel_index(np.argmax(scores), scores.shape)
                    field_path = self.observable_fields[observable_index]
                    sensor = sensors[field_path]

                    # A complete residual column is the new basis, copied without RAM matrix allocation.
                    self._copy_column(residuals, snapshot_index, basis_matrix, basis_index, number_of_rows)
                    candidates = working_candidates[field_path]
                    measurements = sensor.measure(basis_matrix, candidates, column=basis_index)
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
                    sensor_types.append(sensor.kind)
                    scaling_factors[basis_index] = scaling
                    sensor_coordinates[basis_index] = sensor.mesh["centroids"][local_index]

                    # Hierarchical GEIM fills one new row. Each entry is the
                    # new sensor reading on an earlier basis, divided by its scale.
                    for j in range(basis_index + 1):
                        reading = sensor.measure(basis_matrix, local_index, column=j)
                        interpolation_matrix[basis_index, j] = reading / scaling
                    if not np.all(np.isfinite(interpolation_matrix[basis_index])):
                        raise ValueError("Interpolation matrix contains nonfinite values.")

                    self._update_residuals(
                        residuals, basis_matrix, basis_index, sensor, local_index, scaling
                    )
                    self._apply_dead_radius(
                        working_candidates, working_masks, field_layout, training_result,
                        field_path, sensor_coordinates[basis_index]
                    )
                    logger.info("GEIM basis %d/%d selected %s at cell %d.", basis_index + 1, self.rank, field_path, local_index)

                summary = {
                    "model_path": model_path,
                    "trained_rank": self.rank,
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
                    "condition_numbers": check_interpolation(interpolation_matrix),
                }
                self._write_model(model_file, training_result, summary)
            staged_model.replace(model_path)
        return summary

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

        weights = np.asarray(result["volume_weights"])
        if weights.shape != (rows,):
            raise ValueError(f"{label} volume_weights must have shape ({rows},).")
        if not np.all(np.isfinite(weights) & (weights > 0)):
            raise ValueError(f"{label} volume_weights must be finite and strictly positive.")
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
                block = source[start:stop, column]
                if not np.isfinite(block).all():
                    raise ValueError(f"Training snapshot column {column} contains nonfinite values.")
                target[start:stop, column] = block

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

    def _update_residuals(
        self,
        residuals: Any,
        basis: Any,
        basis_index: int,
        sensor: Sensor,
        cell: int,
        scaling_factor: float,
    ) -> None:
        """Subtract the new basis contribution from each residual column."""
        number_of_rows, number_of_snapshots = residuals.shape
        for snapshot_index in range(number_of_snapshots):
            reading = sensor.measure(residuals, cell, column=snapshot_index)
            coefficient = reading / scaling_factor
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

    def _write_model(self, file: Any, result: dict, summary: dict) -> None:
        """Save the same sensor choices returned by fit alongside the basis."""
        layout = result["field_layout"]
        attributes = {
            "algorithm_name": "SensorFOAM GEIM",
            "format_version": "1",
            "trained_rank": self.rank,
            "number_of_degrees_of_freedom": result["shape"][0],
            "number_of_training_snapshots": result["shape"][1],
            "matrix_orientation": "degrees_of_freedom_by_snapshots",
            "norm": self.norm,
            "apply_active_mask_to_norm": self.apply_active_mask_to_norm,
            "dead_radius": -1.0 if self.dead_radius is None else self.dead_radius,
            "dead_radius_scope": self.dead_radius_scope,
            "zero_tolerance": self.zero_tolerance,
            "active_mask_meaning": "True means active or eligible",
            "sensor_field_indices_meaning": "index into the complete field_layout ordering",
            "field_layout_json": json.dumps(layout),
            "observable_fields_json": json.dumps(self.observable_fields),
            "all_field_paths_json": json.dumps(list(layout)),
            "sensor_definitions_json": json.dumps(summary["sensor_definitions"]),
            "training_snapshot_ids_json": json.dumps(result["snapshot_ids"]),
        }
        file.attrs.update(attributes)
        for key in (
            "interpolation_matrix", "scaling_factors", "sensor_field_indices",
            "sensor_snapshot_indices", "sensor_local_indices", "sensor_coordinates",
        ):
            file.create_dataset(key, data=summary[key])
        for key in ("sensor_field_paths", "sensor_snapshot_ids", "sensor_types"):
            file.create_dataset(key, data=summary[key], dtype=_h5py().string_dtype())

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
            self.sensor_field_paths = file["sensor_field_paths"].asstr()[:].tolist()
            self.sensor_local_indices = file["sensor_local_indices"][:]
            self.sensor_types = file["sensor_types"].asstr()[:].tolist()
            self.scaling_factors = file["scaling_factors"][:]
            self.interpolation_matrix = file["interpolation_matrix"][:]
            self.row_chunk_size = file["basis_matrix"].chunks[0]

    def measure(self, testing_result: dict, rank: int) -> np.ndarray:
        """Return normalized readings with shape (rank, number of snapshots).

        Reconstruction and noise analysis use this same matrix. The first
        row corresponds to the first selected sensor. Each row is divided
        by the scaling factor learned during training.
        """
        if (isinstance(rank, bool) or not isinstance(rank, (int, np.integer))
                or not 1 <= rank <= self.trained_rank):
            raise ValueError(f"rank must be between 1 and trained rank {self.trained_rank}.")
        self._validate_testing_result(testing_result)
        fields = self.sensor_field_paths[:rank]
        sensors = {
            field: Sensor(testing_result, field, self.sensor_definitions[field])
            for field in set(fields)
        }
        columns = testing_result["shape"][1]
        readings = np.empty((rank, columns))
        on_disk = testing_result["storage"] == "hdf5"
        source = _h5py().File(testing_result["hdf5_path"], "r") if on_disk else nullcontext()
        with source as file:
            matrix = file["data"] if on_disk else testing_result["matrix"]
            for i, field in enumerate(fields):
                cell = self.sensor_local_indices[i]
                sensor = sensors[field]
                # Read one state at a time from disk, even for spatial averages.
                if on_disk:
                    for column in range(columns):
                        readings[i, column] = sensor.measure(matrix, cell, column=column)
                else:
                    readings[i] = sensor.measure(matrix, cell)
        if not np.isfinite(readings).all():
            raise ValueError("Testing measurements must be finite.")
        return readings / self.scaling_factors[:rank, None]

    def reconstruct(
        self,
        testing_result: dict,
        rank: int,
        storage: str = "same",
        output_path: str | Path | None = None,
        overwrite: bool = False,
    ) -> dict:
        """Reconstruct all fields using the first rank trained measurements.

        By default the output uses the input storage. For HDF5 output,
        provide a destination distinct from the model and snapshot files.
        Only the small measurement matrix and a chunk of the basis need to
        be held in memory while reconstructing a disk-backed result.
        """
        h5py = _h5py()
        if storage not in {"same", "memory", "hdf5"}:
            raise ValueError("storage must be 'same', 'memory', or 'hdf5'.")
        readings = self.measure(testing_result, rank)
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
        try:
            with h5py.File(self.model_path, "r") as model:
                basis = model["basis_matrix"]
                for column in range(columns):
                    coefficients = np.linalg.solve(
                        self.interpolation_matrix[:rank, :rank], readings[:, column]
                    )
                    for start in range(0, rows, self.row_chunk_size):
                        stop = min(start + self.row_chunk_size, rows)
                        output_matrix[start:stop, column] = basis[start:stop, :rank] @ coefficients
        finally:
            if output_file is not None:
                output_file.close()
        return {
            "storage": selected_storage,
            "matrix": output_matrix if selected_storage == "memory" else None,
            "hdf5_path": destination,
            "shape": (rows, columns),
            "snapshot_ids": testing_result["snapshot_ids"],
            "rank": rank,
            "model_path": self.model_path,
        }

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
