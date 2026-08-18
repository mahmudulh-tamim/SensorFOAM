"""A small, educational point-sensor Discrete GEIM implementation.

This module deliberately implements only DGEIM.  SensorFOAM's existing GEIM
implementation remains separate because it has different basis-selection and
sensor-functional responsibilities.
"""

from __future__ import annotations

import numpy as np

from .decomposition.pod import PODCalculator


class DGEIM(PODCalculator):
    """Build point sensors for weighted POD modes and reconstruct new snapshots.

    DGEIM starts from POD modes rather than greedily choosing snapshot columns.
    For DGEIM rank ``r``, the parent :class:`PODCalculator` computes exactly
    ``r`` modes.  At each iteration DGEIM selects an observable field by its
    normalized residual norm, selects one active physical cell inside that
    field, and, except at the final step, interpolates the next POD mode to
    form the residual used by the following sensor-selection iteration.

    Snapshot rows are degrees of freedom and columns are snapshots.  A DGEIM
    point sensor reads one scalar row at one physical cell.  Therefore this
    initial implementation allows scalar fields and stored vector magnitudes,
    but rejects raw ``vector_components`` fields as observables.

    Sensor eligibility follows the current SensorFOAM convention: True means
    active and False means excluded.  The effective physical-cell mask is the
    Boolean AND of the field's region mask and its field mask.  Masks restrict
    placement always, and optionally restrict field-norm calculations when
    ``apply_active_mask_to_norm`` is true.  Masks never zero or otherwise alter
    POD modes.

    The learned basis is exactly ``pod_modes[:, :rank]``.  At selected rows
    ``p_i`` and basis modes ``phi_j``, the interpolation matrix is
    ``A[i, j] = phi_j[p_i]``.  Both the offline next-mode interpolation and
    online reconstruction use ``np.linalg.solve``; this class never builds an
    explicit inverse or silently regularizes a singular system.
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
    ) -> None:
        """Configure DGEIM and its inherited weighted POD calculation.

        Args:
            rank: Number of DGEIM basis modes and point sensors to select.
            observable_fields: Nonempty, unique field paths eligible for sensors.
            center: Use the training row mean before POD and reconstruction.
            scale_fields: Normalize fields by training field norms before POD.
            norm: ``"weighted_l2"`` or ``"linf"`` for scores and scaling.
            apply_active_mask_to_norm: Whether masks limit residual field norms.
            zero_tolerance: Positive threshold for treating field norms or
                preprocessing scales as numerically negligible.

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
        self._training_result: dict[str, object] | None = None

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
                    f"Point-DGEIM observable {field_path!r} must be scalar or stored "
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

    def _field_score(self, residual_mode: np.ndarray, field_path: str) -> float:
        """Return a field's normalized residual score for one POD iteration.

        Args:
            residual_mode: Current residual POD mode with shape ``(N,)``.
            field_path: Observable field to score by path, not list position.

        Returns:
            ``norm(residual field) / norm(current POD field)``.

        Raises:
            ValueError: If the current POD field norm is zero or negligible.
        """
        assert self.pod_modes is not None and self.volume_weights is not None
        layout = self.field_layout[field_path]
        start, stop = int(layout["start"]), int(layout["stop"])
        mask = self._effective_masks[field_path]
        residual_field = residual_mode[start:stop]
        current_mode_field = self._current_pod_mode[start:stop]
        weights = self.volume_weights[start:stop]
        if self.apply_active_mask_to_norm:
            residual_field = residual_field[mask]
            current_mode_field = current_mode_field[mask]
            weights = weights[mask]
        residual_norm = float(self._compute_norm(residual_field[:, None], weights)[0])
        mode_norm = float(self._compute_norm(current_mode_field[:, None], weights)[0])
        if mode_norm <= self.zero_tolerance:
            raise ValueError(f"POD field norm for {field_path!r} is zero or negligible.")
        return residual_norm / mode_norm

    def _available_local_indices(
        self, field_path: str, selected_global_rows: list[int]
    ) -> np.ndarray:
        """Return active local cells whose global rows have not been used.

        A repeated sensor row would duplicate a measurement equation.  DGEIM
        therefore removes already selected global rows before the next sensor
        is chosen.  An empty result means this field is exhausted.
        """
        start = int(self.field_layout[field_path]["start"])
        used_rows = set(selected_global_rows)
        active_local_indices = np.flatnonzero(self._effective_masks[field_path])
        return np.asarray(
            [
                local_index
                for local_index in active_local_indices
                if start + int(local_index) not in used_rows
            ],
            dtype=int,
        )

    def _select_sensor(
        self, residual_mode: np.ndarray, selected_global_rows: list[int]
    ) -> tuple[str, int, int, np.ndarray]:
        """Choose one unused active point sensor from normalized field scores.

        Fields with no unused active cells are skipped.  The field score is the
        residual norm divided by the current POD-mode norm, so naturally larger
        physical fields do not win solely because of their scale.
        """
        scored_fields: list[tuple[str, np.ndarray, float]] = []
        for field_path in self.observable_fields:
            candidates = self._available_local_indices(field_path, selected_global_rows)
            if candidates.size:
                scored_fields.append(
                    (field_path, candidates, self._field_score(residual_mode, field_path))
                )
        if not scored_fields:
            raise ValueError(
                f"DGEIM candidate sensors were exhausted before rank {self.rank}; "
                f"iteration {len(selected_global_rows) + 1} has no distinct active rows."
            )

        scores = [score for _field, _candidates, score in scored_fields]
        observable_position = int(np.argmax(scores))
        field_path, candidate_local_indices, _score = scored_fields[observable_position]
        layout = self.field_layout[field_path]
        start = int(layout["start"])
        residual_field = residual_mode[start : int(layout["stop"])]
        candidate_position = int(np.argmax(np.abs(residual_field[candidate_local_indices])))
        sensor_local_index = int(candidate_local_indices[candidate_position])
        sensor_global_row = start + sensor_local_index
        assert self._training_result is not None
        centroids = np.asarray(
            self._training_result["mesh"][layout.get("region")]["centroids"], dtype=float
        )
        return field_path, sensor_local_index, sensor_global_row, centroids[sensor_local_index].copy()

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
        """Calculate POD modes, choose DGEIM point sensors, and build ``A``.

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
        # Validate observable metadata before allocating a dense matrix for SVD.
        self._validate_dgeim_fields(training_result)
        super().fit(training_result)
        self._training_result = training_result
        assert self.pod_modes is not None

        selected_fields: list[str] = []
        selected_local_indices: list[int] = []
        selected_global_rows: list[int] = []
        selected_coordinates: list[np.ndarray] = []
        current_interpolant = np.zeros(self.pod_modes.shape[0], dtype=float)

        # This loop follows the DGEIM residual recursion directly: choose a
        # sensor for phi_m, then interpolate phi_(m+1) for the next residual.
        for mode_index in range(self.rank):
            self._current_pod_mode = self.pod_modes[:, mode_index]
            # At the first step r_0 equals phi_0.  Later, the residual is
            # phi_m minus its previous interpolant, revealing what earlier
            # POD modes do not yet represent and where a new sensor is useful.
            residual_mode = self._current_pod_mode - current_interpolant
            field_path, local_index, global_row, coordinate = self._select_sensor(
                residual_mode, selected_global_rows
            )
            selected_fields.append(field_path)
            selected_local_indices.append(local_index)
            selected_global_rows.append(global_row)
            selected_coordinates.append(coordinate)

            active_rows = np.asarray(selected_global_rows, dtype=int)
            # The selected sensor rows are p_i and active_basis contains the
            # admitted modes.  Thus active_matrix[i, j] is phi_j at p_i.
            active_basis = self.pod_modes[:, : mode_index + 1]
            active_matrix = active_basis[active_rows, :]
            if mode_index < self.rank - 1:
                # Evaluating the next mode at p_i forms b in A d = b.
                right_hand_side = self.pod_modes[active_rows, mode_index + 1]
                try:
                    # Solve directly for d instead of constructing an inverse.
                    coefficients = np.linalg.solve(active_matrix, right_hand_side)
                except np.linalg.LinAlgError as exc:
                    raise ValueError(
                        f"DGEIM interpolation matrix is singular at iteration {mode_index}."
                    ) from exc
                # This mode combination is the next interpolant over every
                # matrix row and prepares the following residual recursion.
                current_interpolant = active_basis @ coefficients

        self.basis_matrix = self.pod_modes[:, : self.rank]
        self.sensor_field_paths = selected_fields
        self.sensor_local_indices = np.asarray(selected_local_indices, dtype=int)
        self.sensor_global_rows = np.asarray(selected_global_rows, dtype=int)
        self.sensor_coordinates = np.asarray(selected_coordinates, dtype=float)
        self.interpolation_matrix = self.basis_matrix[self.sensor_global_rows, :]
        try:
            # The last iteration has no next-mode solve, so check that the
            # completed rank-by-rank interpolation system is nonsingular.
            np.linalg.solve(self.interpolation_matrix, np.zeros(self.rank))
        except np.linalg.LinAlgError as exc:
            raise ValueError("Final DGEIM interpolation matrix is singular.") from exc
        return {
            "rank": self.rank,
            "pod_modes": self.pod_modes,
            "singular_values": self.singular_values,
            "interpolation_matrix": self.interpolation_matrix,
            "sensor_field_paths": list(self.sensor_field_paths),
            "sensor_local_indices": self.sensor_local_indices.copy(),
            "sensor_global_rows": self.sensor_global_rows.copy(),
            "sensor_coordinates": self.sensor_coordinates.copy(),
        }

    def reconstruct(self, testing_result: dict[str, object], rank: int | None = None) -> dict[str, object]:
        """Reconstruct testing snapshots from their selected point measurements.

        Args:
            testing_result: Compatible builder result; it can be memory or HDF5
                storage.  Its preprocessing always uses training statistics.
            rank: Sensor and POD-basis count.  ``None`` uses the full trained
                DGEIM rank; otherwise it must be from one through that rank.

        Returns:
            Dictionary containing physical ``matrix``, processed reconstruction,
            interpolation coefficients, and the rank actually used.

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
        active_rows = self.sensor_global_rows[:reconstruction_rank]
        sensor_measurements = processed_testing[active_rows, :]
        try:
            coefficients = np.linalg.solve(active_matrix, sensor_measurements)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Selected DGEIM interpolation matrix is singular during reconstruction.") from exc
        reconstructed_processed = self.basis_matrix[:, :reconstruction_rank] @ coefficients
        return {
            "matrix": self._restore_snapshots(reconstructed_processed),
            "processed_matrix": reconstructed_processed,
            "coefficients": coefficients,
            "rank": reconstruction_rank,
        }
