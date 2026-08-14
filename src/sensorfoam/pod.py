"""Educational volume-weighted Proper Orthogonal Decomposition tools.

The public snapshot-matrix convention used here matches SensorFOAM: rows are
degrees of freedom and columns are snapshots.  ``PODCalculator`` deliberately
has no knowledge of sensors or interpolation.  It only prepares a training
matrix and finds a reusable volume-weighted POD basis.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class PODCalculator:
    """Compute a volume-weighted POD basis from a SensorFOAM result dictionary.

    POD finds a small collection of spatial modes that describes the variation
    in a training snapshot matrix.  If ``S_p`` is the processed matrix with
    shape ``(number_of_rows, number_of_snapshots)`` and ``M`` contains the
    positive volume weight for every row, this class computes

    ``M**(1/2) S_p = U Sigma Vt`` and ``Phi = M**(-1/2) U``.

    ``Phi`` is stored in :attr:`pod_modes`.  Its columns satisfy the physical
    volume-weighted orthonormality relationship
    ``Phi.T @ (volume_weights[:, None] * Phi) = I``.  The division by square
    root volume is necessary because NumPy's SVD makes ``U`` Euclidean
    orthonormal, whereas physical field norms are volume weighted.

    The public matrix orientation is never transposed: matrix rows are scalar
    degrees of freedom and matrix columns are training snapshots.  A vector
    component field already has one aligned volume weight per component row in
    the builder result, so no region or component reconstruction is needed.

    Optional preprocessing is deliberately separate from the SVD.  Centering
    subtracts the row-wise training mean.  Field scaling divides each field
    block by its largest training field norm.  Thus modes and singular values
    describe the processed representation when either option is enabled.  The
    mean is *not* added to POD modes; it is only restored to reconstructed
    snapshots by :meth:`_restore_snapshots`.

    The exact dense NumPy SVD used here needs the complete processed matrix in
    memory.  HDF5 builder results are supported as input, but their ``/data``
    dataset is intentionally read into memory before calculating the SVD.

    Args:
        number_of_modes: Number of POD modes to retain.  It must be at least
            one and cannot exceed the smaller matrix dimension during fit.
        center: If true, subtract the row-wise training mean before the SVD.
        scale_fields: If true, normalize each field by its largest training
            norm after centering.
        norm: ``"weighted_l2"`` or ``"linf"`` for field scaling.
        zero_tolerance: Positive threshold used to reject zero field scales.

    Learned public arrays after :meth:`fit` are ``pod_modes`` with shape
    ``(number_of_rows, number_of_modes)``, ``singular_values`` with shape
    ``(min(number_of_rows, number_of_snapshots),)``, and ``mean_snapshot``
    with shape ``(number_of_rows,)``.  ``field_scales`` is a dictionary keyed
    by field path.
    """

    def __init__(
        self,
        number_of_modes: int,
        center: bool = False,
        scale_fields: bool = False,
        norm: str = "weighted_l2",
        zero_tolerance: float = 1e-14,
    ) -> None:
        """Store a small POD configuration without reading any snapshots.

        Args:
            number_of_modes: Requested retained POD mode count.
            center: Whether fit subtracts the training row mean.
            scale_fields: Whether fit normalizes field blocks.
            norm: Field norm used only when ``scale_fields`` is true.
            zero_tolerance: Small positive threshold for safe scale checks.

        Raises:
            ValueError: If the configuration cannot define a valid POD fit.
        """
        if not isinstance(number_of_modes, int) or isinstance(number_of_modes, bool):
            raise ValueError("number_of_modes must be an integer.")
        if number_of_modes < 1:
            raise ValueError("number_of_modes must be at least one.")
        if not isinstance(center, bool):
            raise ValueError("center must be a Boolean value.")
        if not isinstance(scale_fields, bool):
            raise ValueError("scale_fields must be a Boolean value.")
        if norm not in {"weighted_l2", "linf"}:
            raise ValueError("norm must be 'weighted_l2' or 'linf'.")
        if not np.isfinite(zero_tolerance) or zero_tolerance <= 0:
            raise ValueError("zero_tolerance must be finite and positive.")

        self.number_of_modes = number_of_modes
        self.center = center
        self.scale_fields = scale_fields
        self.norm = norm
        self.zero_tolerance = float(zero_tolerance)

        # These attributes become useful, inspectable learned state after fit.
        self.pod_modes: np.ndarray | None = None
        self.singular_values: np.ndarray | None = None
        self.mean_snapshot: np.ndarray | None = None
        self.field_scales: dict[str, float] = {}
        self.training_shape: tuple[int, int] | None = None
        self.field_layout: dict[str, dict[str, object]] = {}
        self.volume_weights: np.ndarray | None = None
        self.snapshot_ids: list[object] = []
        self.processed_snapshots: np.ndarray | None = None

    def _validate_training_result(self, training_result: dict[str, object]) -> tuple[int, int]:
        """Validate result metadata before loading a dense training matrix.

        Args:
            training_result: Dictionary returned by ``SnapshotMatrixBuilder``.

        Returns:
            The validated ``(number_of_rows, number_of_snapshots)`` shape.

        Raises:
            ValueError: If required metadata, matrix dimensions, weights, or
                requested POD rank are invalid.
        """
        if not isinstance(training_result, dict):
            raise ValueError("training_result must be a result dictionary.")
        required_keys = {
            "storage", "shape", "snapshot_ids", "field_layout", "volume_weights"
        }
        missing = sorted(required_keys.difference(training_result))
        if missing:
            raise ValueError(f"training_result is missing keys: {missing}.")

        shape = training_result["shape"]
        if not isinstance(shape, (tuple, list)) or len(shape) != 2:
            raise ValueError("training_result['shape'] must be a two-item shape.")
        number_of_rows, number_of_snapshots = (int(shape[0]), int(shape[1]))
        if number_of_rows < 1 or number_of_snapshots < 1:
            raise ValueError("The snapshot matrix must have at least one row and column.")
        if self.number_of_modes > min(number_of_rows, number_of_snapshots):
            raise ValueError(
                "number_of_modes cannot exceed min(number_of_rows, number_of_snapshots)."
            )

        snapshot_ids = training_result["snapshot_ids"]
        if len(snapshot_ids) != number_of_snapshots:
            raise ValueError("snapshot_ids must have one entry per snapshot column.")
        field_layout = training_result["field_layout"]
        if not isinstance(field_layout, dict) or not field_layout:
            raise ValueError("field_layout must be a nonempty dictionary.")
        self._validate_field_layout(field_layout, number_of_rows)

        volume_weights = np.asarray(training_result["volume_weights"], dtype=float)
        if volume_weights.shape != (number_of_rows,):
            raise ValueError("volume_weights must have shape (number_of_rows,).")
        if not np.all(np.isfinite(volume_weights)):
            raise ValueError("volume_weights must contain only finite values.")
        if np.any(volume_weights <= 0):
            raise ValueError("volume_weights must be strictly positive.")
        return number_of_rows, number_of_snapshots

    def _validate_field_layout(
        self, field_layout: dict[str, dict[str, object]], number_of_rows: int
    ) -> None:
        """Check that field paths describe valid row blocks without gaps.

        Args:
            field_layout: Builder layout keyed by field path.
            number_of_rows: Total expected matrix-row count.

        Raises:
            ValueError: If a field range is malformed or does not cover the
                combined snapshot matrix exactly.
        """
        expected_start = 0
        for field_path, layout in field_layout.items():
            if not isinstance(field_path, str) or not isinstance(layout, dict):
                raise ValueError("field_layout must map field paths to dictionaries.")
            if "start" not in layout or "stop" not in layout:
                raise ValueError(f"field_layout entry for {field_path!r} needs start and stop.")
            start, stop = int(layout["start"]), int(layout["stop"])
            if start != expected_start or stop <= start:
                raise ValueError(f"field_layout has an invalid row range for {field_path!r}.")
            expected_start = stop
        if expected_start != number_of_rows:
            raise ValueError("field_layout row ranges must cover the whole snapshot matrix.")

    def _load_snapshot_matrix(self, result: dict[str, object]) -> np.ndarray:
        """Load a complete snapshot matrix from memory or an HDF5 ``/data`` dataset.

        Args:
            result: Validated builder result dictionary.

        Returns:
            A floating dense array with rows as degrees of freedom and columns
            as snapshots.

        Raises:
            ValueError: If storage metadata is unsupported or inconsistent.
            RuntimeError: If HDF5 support is unavailable for an HDF5 result.
        """
        storage = result["storage"]
        if storage == "memory":
            if "matrix" not in result:
                raise ValueError("A memory result must contain 'matrix'.")
            return np.asarray(result["matrix"], dtype=float)
        if storage == "hdf5":
            hdf5_path = result.get("hdf5_path")
            if hdf5_path is None:
                raise ValueError("An HDF5 result must contain 'hdf5_path'.")
            try:
                import h5py
            except ImportError as exc:  # pragma: no cover - environment dependent
                raise RuntimeError("h5py is required to read an HDF5 POD input.") from exc
            with h5py.File(Path(hdf5_path), "r") as hdf5_file:
                if "data" not in hdf5_file:
                    raise ValueError("HDF5 snapshot result does not contain /data.")
                return np.asarray(hdf5_file["data"][:], dtype=float)
        raise ValueError("storage must be 'memory' or 'hdf5'.")

    def _center_snapshots(self, snapshot_matrix: np.ndarray) -> np.ndarray:
        """Subtract and store the training mean when centering is enabled.

        Args:
            snapshot_matrix: Physical training values with shape ``(N, Ns)``.

        Returns:
            Centered training values of the same shape.

        Mathematical meaning:
            Centered POD represents fluctuations: ``u - mean_snapshot``.  The
            mean remains separate from POD modes and is restored only later.
        """
        if self.center:
            self.mean_snapshot = np.mean(snapshot_matrix, axis=1)
            return snapshot_matrix - self.mean_snapshot[:, None]
        self.mean_snapshot = np.zeros(snapshot_matrix.shape[0], dtype=float)
        return snapshot_matrix.copy()

    def _compute_norm(self, values: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Compute one configured norm for each column of a field block.

        Args:
            values: Field values with shape ``(field_rows, snapshots)``.
            weights: Aligned row volumes with shape ``(field_rows,)``.

        Returns:
            One nonnegative norm per snapshot column.

        Mathematical meaning:
            ``weighted_l2`` evaluates ``sqrt(sum(values**2 * weights))`` and
            ``linf`` evaluates the largest absolute field value.
        """
        if self.norm == "weighted_l2":
            return np.sqrt(np.sum(values**2 * weights[:, None], axis=0))
        return np.max(np.abs(values), axis=0)

    def _compute_field_scales(self, centered_snapshots: np.ndarray) -> dict[str, float]:
        """Find the maximum training norm for every named field block.

        Args:
            centered_snapshots: Training values after optional centering.

        Returns:
            Dictionary mapping each field path to a positive scale.

        Raises:
            ValueError: If a requested field scale would be zero or negligible.
        """
        assert self.volume_weights is not None
        scales: dict[str, float] = {}
        for field_path, layout in self.field_layout.items():
            start, stop = int(layout["start"]), int(layout["stop"])
            field_norms = self._compute_norm(
                centered_snapshots[start:stop, :], self.volume_weights[start:stop]
            )
            scale = float(np.max(field_norms))
            if scale <= self.zero_tolerance:
                raise ValueError(
                    f"Field {field_path!r} has a zero or negligible training scale."
                )
            scales[field_path] = scale
        return scales

    def _scale_snapshots(
        self, centered_snapshots: np.ndarray, field_scales: dict[str, float]
    ) -> np.ndarray:
        """Divide each field row block by its already determined scale.

        Args:
            centered_snapshots: Matrix after mean subtraction.
            field_scales: Positive scale keyed by every field path.

        Returns:
            A processed matrix with the same shape as the input.

        Raises:
            ValueError: If a field scale is absent or unsafe.
        """
        processed = centered_snapshots.copy()
        for field_path, layout in self.field_layout.items():
            scale = field_scales.get(field_path)
            if scale is None or scale <= self.zero_tolerance:
                raise ValueError(f"No valid training scale is available for {field_path!r}.")
            start, stop = int(layout["start"]), int(layout["stop"])
            processed[start:stop, :] /= scale
        return processed

    def _preprocess_snapshots(self, snapshot_matrix: np.ndarray) -> np.ndarray:
        """Apply training preprocessing and store the mean and field scales.

        Args:
            snapshot_matrix: Physical training matrix of shape ``(N, Ns)``.

        Returns:
            Processed training matrix used by the weighted SVD.
        """
        centered = self._center_snapshots(snapshot_matrix)
        if self.scale_fields:
            self.field_scales = self._compute_field_scales(centered)
            return self._scale_snapshots(centered, self.field_scales)
        self.field_scales = {field_path: 1.0 for field_path in self.field_layout}
        return centered

    def _preprocess_with_training_statistics(self, snapshot_matrix: np.ndarray) -> np.ndarray:
        """Process new snapshots using *training* means and scales only.

        Args:
            snapshot_matrix: Physical matrix with the trained row ordering.

        Returns:
            Matrix in the trained POD coordinate system.

        Raises:
            RuntimeError: If called before :meth:`fit`.
            ValueError: If the matrix has incompatible dimensions.
        """
        if self.mean_snapshot is None or self.training_shape is None:
            raise RuntimeError("PODCalculator must be fitted before preprocessing new snapshots.")
        if snapshot_matrix.ndim != 2 or snapshot_matrix.shape[0] != self.training_shape[0]:
            raise ValueError("New snapshots must have the trained number of matrix rows.")
        centered = snapshot_matrix - self.mean_snapshot[:, None]
        return self._scale_snapshots(centered, self.field_scales)

    def _restore_snapshots(self, processed_snapshots: np.ndarray) -> np.ndarray:
        """Undo training field scaling and then restore the training mean.

        Args:
            processed_snapshots: Processed reconstruction of shape ``(N, Ns)``.

        Returns:
            Reconstruction in the original physical field scaling.

        Raises:
            RuntimeError: If the calculator has not been fitted.
            ValueError: If the reconstruction row count is incompatible.
        """
        if self.mean_snapshot is None or self.training_shape is None:
            raise RuntimeError("PODCalculator must be fitted before restoring snapshots.")
        if processed_snapshots.ndim != 2 or processed_snapshots.shape[0] != self.training_shape[0]:
            raise ValueError("Processed snapshots must have the trained number of rows.")
        restored = processed_snapshots.copy()
        for field_path, layout in self.field_layout.items():
            start, stop = int(layout["start"]), int(layout["stop"])
            restored[start:stop, :] *= self.field_scales[field_path]
        return restored + self.mean_snapshot[:, None]

    def fit(self, training_result: dict[str, object]) -> dict[str, object]:
        """Preprocess a builder result and calculate the requested POD modes.

        Args:
            training_result: Current ``SnapshotMatrixBuilder.build`` result.
                It may store the matrix directly or reference an HDF5 ``/data``
                dataset.  Its rows are degrees of freedom and columns snapshots.

        Returns:
            A plain dictionary containing POD modes, raw weighted-SVD singular
            values, training mean, field scales, mode count, and training shape.

        Raises:
            ValueError: If metadata, matrix values, weights, or dimensions are
                invalid.
            RuntimeError: If HDF5 input cannot be read.
        """
        number_of_rows, number_of_snapshots = self._validate_training_result(training_result)
        snapshot_matrix = self._load_snapshot_matrix(training_result)
        if snapshot_matrix.ndim != 2 or snapshot_matrix.shape != (number_of_rows, number_of_snapshots):
            raise ValueError("The loaded snapshot matrix does not match training_result['shape'].")
        if not np.all(np.isfinite(snapshot_matrix)):
            raise ValueError("The snapshot matrix must contain only finite values.")

        self.training_shape = (number_of_rows, number_of_snapshots)
        self.field_layout = {
            field_path: dict(layout)
            for field_path, layout in training_result["field_layout"].items()
        }
        self.volume_weights = np.asarray(training_result["volume_weights"], dtype=float).copy()
        self.snapshot_ids = list(training_result["snapshot_ids"])
        self.processed_snapshots = self._preprocess_snapshots(snapshot_matrix)

        sqrt_weights = np.sqrt(self.volume_weights)
        # ``sqrt_weights[:, None]`` has shape (N, 1), so NumPy applies each row
        # volume to every snapshot column without constructing diag(M).
        weighted_snapshots = self.processed_snapshots * sqrt_weights[:, None]
        U, singular_values, _Vt = np.linalg.svd(weighted_snapshots, full_matrices=False)
        self.singular_values = singular_values
        self.pod_modes = U[:, : self.number_of_modes] / sqrt_weights[:, None]

        return {
            "pod_modes": self.pod_modes,
            "singular_values": self.singular_values,
            "mean_snapshot": self.mean_snapshot,
            "field_scales": dict(self.field_scales),
            "number_of_modes": self.number_of_modes,
            "training_shape": self.training_shape,
        }
