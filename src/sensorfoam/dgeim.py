"""Discrete GEIM selects measurements on a weighted POD basis."""

from __future__ import annotations

import numpy as np

from ._numerics import check_interpolation
from .decomposition.pod import PODCalculator
from .sensors import Sensor, make_sensors


class DGEIM(PODCalculator):
    """Choose sensors on POD modes and interpolate their measurements.

    Each iteration selects the field with the largest relative residual
    and the eligible cell with the largest absolute sensor reading.
    Region and field masks restrict placement. They can also restrict
    the field norms, while the POD modes always span the entire domain.

    Entry (i, j) of the interpolation matrix is sensor i applied to mode j.
    DGEIM requires linear measurements of the stored state. For velocity,
    store the speed with vector_mode="magnitude" before fitting POD.
    """

    def __init__(
        self,
        rank: int,
        observable_fields: list[str],
        center: bool = True,
        scale_fields: bool = True,
        norm: str = "weighted_l2",
        apply_active_mask_to_norm: bool = True,
        zero_tolerance: float = 1e-14,
        sensor_definitions: dict[str, dict] | None = None,
    ) -> None:
        """Configure DGEIM and its inherited weighted POD calculation.

        Args:
            rank: Number of DGEIM basis modes and sensors to select.
            observable_fields: Nonempty, unique field paths eligible for sensors.
            center: Use the training row mean before POD and reconstruction.
            scale_fields: Normalize fields by training field norms before POD.
            norm: ``"weighted_l2"`` or ``"linf"`` for scores and scaling.
            apply_active_mask_to_norm: Whether masks limit residual field norms.
            zero_tolerance: Positive threshold for treating field norms or
                preprocessing scales as numerically negligible.
            sensor_definitions: Optional measurement rules keyed by field path,
                using the same dictionaries as GEIMTrainer.

        Raises:
            ValueError: If rank or observable field configuration is invalid.
        """
        if not isinstance(rank, int) or isinstance(rank, bool) or rank < 1:
            raise ValueError("rank must be an integer at least one.")
        if not isinstance(observable_fields, list) or not observable_fields:
            raise ValueError("observable_fields must be a nonempty list of field paths.")
        if any(not isinstance(field, str) or not field for field in observable_fields):
            raise ValueError("observable_fields must contain nonempty strings.")
        if len(set(observable_fields)) != len(observable_fields):
            raise ValueError("observable_fields must not contain duplicates.")

        if not isinstance(apply_active_mask_to_norm, bool):
            raise ValueError("apply_active_mask_to_norm must be a Boolean value.")

        # DGEIM rank r uses modes zero through r - 1; that exact rank is sufficient.
        super().__init__(
            number_of_modes=rank,
            center=center,
            scale_fields=scale_fields,
            norm=norm,
            zero_tolerance=zero_tolerance,
        )
        self.rank = rank
        self.observable_fields = list(observable_fields)
        self.apply_active_mask_to_norm = apply_active_mask_to_norm

        self.basis_matrix: np.ndarray | None = None
        self.interpolation_matrix: np.ndarray | None = None
        self.sensor_field_paths: list[str] = []
        self.sensor_local_indices = np.empty(0, dtype=int)
        self.sensor_global_rows = np.empty(0, dtype=int)
        self.sensor_coordinates = np.empty((0, 3), dtype=float)
        self._effective_masks: dict[str, np.ndarray] = {}
        self.sensor_definitions = sensor_definitions or {}
        self.sensors: dict[str, Sensor] = {}

    def _validate_dgeim_fields(self, training_result: dict[str, object]) -> None:
        """Validate observables, geometry, and active masks before POD work.

        Args:
            training_result: Builder training result used for the POD fit.

        Raises:
            ValueError: If an observable field is missing, not scalar-valued,
                lacks valid masks, or has no active candidate cells.
        """
        required_keys = {"field_layout", "region_masks", "field_masks", "mesh"}
        missing = sorted(required_keys.difference(training_result))
        if missing:
            raise ValueError(f"DGEIM training metadata is missing keys: {missing}.")
        field_layout = training_result["field_layout"]
        region_masks = training_result["region_masks"]
        field_masks = training_result["field_masks"]
        mesh = training_result["mesh"]
        if not isinstance(field_layout, dict):
            raise ValueError("field_layout must be a dictionary.")
        if not isinstance(region_masks, dict) or not isinstance(field_masks, dict):
            raise ValueError("region_masks and field_masks must be dictionaries.")
        if not isinstance(mesh, dict):
            raise ValueError("mesh must be a dictionary keyed by region.")

        self._effective_masks = {}
        for field_path in self.observable_fields:
            if field_path not in field_layout:
                raise ValueError(f"Observable field {field_path!r} is not in field_layout.")
            layout = field_layout[field_path]
            if layout.get("field_type") not in {"scalar", "vector_magnitude"}:
                raise ValueError(
                    f"DGEIM observable {field_path!r} must be scalar or stored "
                    "vector_magnitude; vector_components are not supported."
                )
            region = layout.get("region")
            if region not in region_masks or field_path not in field_masks:
                raise ValueError(f"Observable field {field_path!r} has incomplete mask metadata.")
            number_of_cells = int(layout.get("number_of_cells", -1))
            region_mask = np.asarray(region_masks[region], dtype=bool)
            field_mask = np.asarray(field_masks[field_path], dtype=bool)
            expected_shape = (number_of_cells,)
            if region_mask.shape != expected_shape or field_mask.shape != expected_shape:
                raise ValueError(
                    f"Observable field {field_path!r} needs physical masks with shape "
                    f"{expected_shape}."
                )
            if region not in mesh or "centroids" not in mesh[region]:
                raise ValueError(f"Observable field {field_path!r} has no region centroids.")
            centroids = np.asarray(mesh[region]["centroids"], dtype=float)
            if centroids.shape != (number_of_cells, 3):
                raise ValueError(
                    f"Centroids for observable field {field_path!r} must have shape "
                    f"({number_of_cells}, 3)."
                )
            effective_mask = region_mask & field_mask
            if not np.any(effective_mask):
                raise ValueError(f"Observable field {field_path!r} has no active sensor cells.")
            self._effective_masks[field_path] = effective_mask

    def _field_score(self, field: str, mode: np.ndarray, residual: np.ndarray) -> float:
        """Score a field by the fraction of its mode norm left unexplained."""
        rows = self.sensors[field].rows
        weights = self.volume_weights[rows]
        # Evaluate the two norms on exactly the same cells.
        values = np.column_stack((residual[rows], mode[rows]))
        if self.apply_active_mask_to_norm:
            mask = self._effective_masks[field]
            values = values[mask]
            weights = weights[mask]
        residual_norm, mode_norm = self._compute_norm(values, weights)
        if mode_norm <= self.zero_tolerance:
            raise ValueError(f"POD field norm for {field!r} is zero or negligible.")
        return residual_norm / mode_norm

    def _select_sensor(
        self, mode: np.ndarray, residual: np.ndarray, available: dict[str, np.ndarray]
    ) -> tuple[str, int]:
        """Find the best field, then compare readings at its unused cells."""
        scores = {}
        for field in self.observable_fields:
            if available[field].any():
                scores[field] = self._field_score(field, mode, residual)
        if not scores:
            raise ValueError(f"DGEIM candidate sensors were exhausted before rank {self.rank}.")

        # Ties go to the first observable, then the lowest eligible cell index.
        field = max(scores, key=scores.get)
        candidates = np.flatnonzero(available[field])
        readings = self.sensors[field].measure(residual, candidates)
        best = np.argmax(np.abs(readings))
        return field, int(candidates[best])

    def _validate_reconstruction_result(self, result: dict[str, object]) -> None:
        """Validate that testing data uses the trained row and field ordering.

        Args:
            result: Builder result dictionary for snapshots to reconstruct.

        Raises:
            RuntimeError: If DGEIM has not been fitted.
            ValueError: If the result has incompatible matrix rows or layouts.
        """
        if self.training_shape is None:
            raise RuntimeError("DGEIM must be fitted before reconstruction.")
        if not isinstance(result, dict) or "shape" not in result or "field_layout" not in result:
            raise ValueError("testing_result must be a builder result dictionary.")
        shape = result["shape"]
        if not isinstance(shape, (tuple, list)) or len(shape) != 2 or int(shape[0]) != self.training_shape[0]:
            raise ValueError("testing_result must have the trained number of matrix rows.")
        if list(result["field_layout"]) != list(self.field_layout):
            raise ValueError("testing_result field paths must match training field order.")
        for field_path, training_layout in self.field_layout.items():
            testing_layout = result["field_layout"][field_path]
            for key in ("start", "stop", "field_type", "vector_mode", "number_of_cells", "region"):
                if testing_layout.get(key) != training_layout.get(key):
                    raise ValueError(f"testing_result layout differs for {field_path!r}, key {key!r}.")

    def fit(self, training_result: dict[str, object]) -> dict[str, object]:
        """Calculate POD modes, choose DGEIM sensors, and build ``A``.

        Args:
            training_result: Current builder result including matrices, field
                layout, masks, mesh centroids, and aligned volume weights.

        Returns:
            Plain learned-state dictionary with POD data, the rank-square
            interpolation matrix, and readable sensor metadata.

        Raises:
            ValueError: If POD, observable field, mask, or interpolation data
                are invalid, including a singular DGEIM interpolation system.
        """
        # A failed refit must not leave a previous interpolation matrix in use.
        self.interpolation_matrix = None
        # Validate observable metadata before allocating a dense matrix for SVD.
        self._validate_dgeim_fields(training_result)
        self.sensors = make_sensors(training_result, self.observable_fields, self.sensor_definitions)
        super().fit(training_result)
        assert self.pod_modes is not None and self.singular_values is not None
        # Centering removes at least one independent snapshot direction.
        tolerance = max(self.training_shape) * np.finfo(float).eps * self.singular_values[0]
        numerical_rank = int(np.count_nonzero(self.singular_values > tolerance))
        if self.rank > numerical_rank:
            raise ValueError(
                f"DGEIM rank {self.rank} exceeds numerical POD rank {numerical_rank}."
            )

        # A used center leaves the candidate list but still contributes to field norms.
        available = {field: mask.copy() for field, mask in self._effective_masks.items()}
        selected_fields = []
        cells = []
        rows = []
        coordinates = []
        interpolation = np.empty((self.rank, self.rank))
        interpolant = np.zeros(self.pod_modes.shape[0])

        for i in range(self.rank):
            mode = self.pod_modes[:, i]
            residual = mode - interpolant
            field, cell = self._select_sensor(mode, residual, available)
            sensor = self.sensors[field]
            available[field][cell] = False
            selected_fields.append(field)
            cells.append(cell)
            coordinates.append(sensor.mesh["centroids"][cell])
            # A spatial reading covers many cells. This row locates its center.
            rows.append(sensor.rows.start + cell)

            # Measure every mode once at the new location. The next column
            # supplies the measurements of the next mode for the small solve.
            interpolation[i] = sensor.measure(self.pod_modes, cell)
            count = i + 1
            if count < self.rank:
                try:
                    coefficients = np.linalg.solve(
                        interpolation[:count, :count], interpolation[:count, count]
                    )
                except np.linalg.LinAlgError as exc:
                    raise ValueError(f"Singular DGEIM interpolation at rank {count}.") from exc
                interpolant = self.pod_modes[:, :count] @ coefficients

        conditions = check_interpolation(interpolation)
        self.basis_matrix = self.pod_modes[:, :self.rank]
        self.sensor_field_paths = selected_fields
        self.sensor_local_indices = np.asarray(cells, dtype=int)
        self.sensor_global_rows = np.asarray(rows, dtype=int)
        self.sensor_coordinates = np.asarray(coordinates, dtype=float)
        self.interpolation_matrix = interpolation
        return {
            "rank": self.rank,
            "pod_modes": self.pod_modes,
            "singular_values": self.singular_values,
            "interpolation_matrix": self.interpolation_matrix,
            "condition_numbers": conditions,
            "sensor_field_paths": list(self.sensor_field_paths),
            "sensor_types": [self.sensors[field].kind for field in selected_fields],
            "sensor_definitions": {
                field: sensor.definition.copy() for field, sensor in self.sensors.items()
            },
            "sensor_local_indices": self.sensor_local_indices.copy(),
            "sensor_global_rows": self.sensor_global_rows.copy(),
            "sensor_coordinates": self.sensor_coordinates.copy(),
        }

    def reconstruct(self, testing_result: dict[str, object], rank: int | None = None) -> dict[str, object]:
        """Reconstruct testing snapshots from their selected measurements.

        Args:
            testing_result: Compatible builder result; it can be memory or HDF5
                storage.  Its preprocessing always uses training statistics.
            rank: Sensor and POD-basis count.  ``None`` uses the full trained
                DGEIM rank; otherwise it must be from one through that rank.

        Returns:
            Dictionary containing physical ``matrix``, processed reconstruction,
            interpolation coefficients, rank, and snapshot metadata for error analysis.

        Raises:
            RuntimeError: If the DGEIM object is not fitted.
            ValueError: If rank or testing layout is invalid, or the selected
                interpolation system is singular.
        """
        if self.interpolation_matrix is None or self.basis_matrix is None:
            raise RuntimeError("DGEIM must be fitted before reconstruction.")
        reconstruction_rank = self.rank if rank is None else rank
        if not isinstance(reconstruction_rank, int) or not 1 <= reconstruction_rank <= self.rank:
            raise ValueError(f"rank must be an integer in [1, {self.rank}].")
        self._validate_reconstruction_result(testing_result)
        testing_matrix = self._load_snapshot_matrix(testing_result)
        expected_shape = tuple(int(value) for value in testing_result["shape"])
        if testing_matrix.shape != expected_shape or not np.all(np.isfinite(testing_matrix)):
            raise ValueError("testing_result matrix must be finite and match its declared shape.")

        processed_testing = self._preprocess_with_training_statistics(testing_matrix)
        active_matrix = self.interpolation_matrix[:reconstruction_rank, :reconstruction_rank]
        sensor_measurements = np.empty((reconstruction_rank, testing_matrix.shape[1]))
        for i in range(reconstruction_rank):
            sensor = self.sensors[self.sensor_field_paths[i]]
            sensor_measurements[i] = sensor.measure(processed_testing, self.sensor_local_indices[i])
        try:
            coefficients = np.linalg.solve(active_matrix, sensor_measurements)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Selected DGEIM interpolation matrix is singular during reconstruction.") from exc
        reconstructed_processed = self.basis_matrix[:, :reconstruction_rank] @ coefficients
        result = {
            "storage": "memory",
            "shape": expected_shape,
            "matrix": self._restore_snapshots(reconstructed_processed),
            "processed_matrix": reconstructed_processed,
            "coefficients": coefficients,
            "rank": reconstruction_rank,
        }
        if "snapshot_ids" in testing_result:
            result["snapshot_ids"] = list(testing_result["snapshot_ids"])
        return result
