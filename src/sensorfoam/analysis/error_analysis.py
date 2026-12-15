"""Compare reconstructed states and weighted basis projections with snapshots.

Every column is one snapshot. The reference result supplies the row layout,
volumes, optional reporting masks and snapshot order. The only model-specific
operation is opening a basis in the same physical coordinates as the truth.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from contextlib import contextmanager, nullcontext
from pathlib import Path

import h5py
import numpy as np

from ..snapshots import read_snapshot_matrix


class ErrorAnalysis(ABC):
    """Shared reconstruction and projection errors for a linear basis.

    Subclasses provide an open, sliceable basis with one mode per column.
    Use a new analyzer if the reference snapshots or masks change.

    Parameters
    ----------
    truth_result : dict
        SnapshotMatrixBuilder result containing the reference states.
    norm : str
        Field error norm, either "weighted_l2" or "linf". Global errors
        combine field norms in quadrature. Projection always minimizes
        the volume-weighted squared error, even when reporting "linf".
    use_active_masks : bool
        Restrict reporting and projection to the reference region and field
        mask intersection. By default, report the entire domain.
    zero_tolerance : float
        Relative errors are undefined for reference norms at or below this
        threshold. They are returned as NaN and omitted from statistics.
    row_chunk_size : int
        Maximum number of state rows read at a time.
    quantiles : sequence of float
        Quantiles in [0, 1]. Defaults give q05, q50 and q95.
    """

    def __init__(
        self,
        truth_result: dict,
        norm: str = "weighted_l2",
        use_active_masks: bool = False,
        zero_tolerance: float = 1e-14,
        row_chunk_size: int = 65_536,
        quantiles=(0.05, 0.5, 0.95),
    ):
        if norm not in ("weighted_l2", "linf"):
            raise ValueError("norm must be 'weighted_l2' or 'linf'.")
        if not np.isfinite(zero_tolerance) or zero_tolerance <= 0:
            raise ValueError("zero_tolerance must be finite and positive.")
        if (
            isinstance(row_chunk_size, bool)
            or not isinstance(row_chunk_size, (int, np.integer))
            or row_chunk_size < 1
        ):
            raise ValueError("row_chunk_size must be a positive integer.")
        self.quantiles = tuple(float(q) for q in quantiles)
        if not self.quantiles or any(not 0 <= q <= 1 for q in self.quantiles):
            raise ValueError("quantiles must be nonempty values in [0, 1].")
        self.norm = norm
        self.use_active_masks = use_active_masks
        self.zero_tolerance = zero_tolerance
        self.row_chunk_size = int(row_chunk_size)
        self.truth_result = truth_result
        self.field_layout = truth_result["field_layout"]
        self.field_paths = list(self.field_layout)
        self.number_of_rows, self.number_of_snapshots = truth_result["shape"]
        if len(truth_result["snapshot_ids"]) != self.number_of_snapshots:
            raise ValueError("Snapshot IDs must match the number of truth columns.")
        self.volume_weights = np.asarray(truth_result["volume_weights"], dtype=float)
        if self.volume_weights.shape != (self.number_of_rows,):
            raise ValueError("volume_weights must align with truth rows.")
        if not np.all(np.isfinite(self.volume_weights) & (self.volume_weights > 0)):
            raise ValueError("volume_weights must be finite and strictly positive.")

        self.report_row_mask = self._report_mask()
        with self._open_basis() as basis:
            if len(basis.shape) != 2 or basis.shape[0] != self.number_of_rows:
                raise ValueError("Basis and truth matrix must have the same number of rows.")
            self.trained_rank = basis.shape[1]
        self.truth_norms = self._field_norms()
        self.global_truth_norm = self._global_norm(self.truth_norms)

    @abstractmethod
    def _open_basis(self):
        """Return a context manager yielding a matrix in physical row order."""

    def _report_mask(self) -> np.ndarray:
        """Expand a physical mask once per component block, never per snapshot."""
        active = np.ones(self.number_of_rows, dtype=bool)
        start = 0
        for field, layout in self.field_layout.items():
            stop = layout["stop"]
            if layout["start"] != start or not start < stop <= self.number_of_rows:
                raise ValueError(f"Invalid row range for {field!r}.")
            if self.use_active_masks:
                region = self.truth_result["region_masks"][layout["region"]]
                local = self.truth_result["field_masks"][field]
                cells = layout["number_of_cells"]
                if np.shape(region) != (cells,) or np.shape(local) != (cells,):
                    raise ValueError(f"Physical masks must align with {field!r}.")
                if stop - start not in (cells, 3 * cells):
                    raise ValueError(f"Unsupported row layout for {field!r}.")
                physical = np.logical_and(region, local)
                active[start:stop] = np.tile(physical, (stop - start) // cells)
            start = stop
        if start != self.number_of_rows:
            raise ValueError("The field layout must cover every truth row.")
        return active

    def _blocks(self, start, stop):
        """Yield a contiguous disk slice and its local reporting mask."""
        for first in range(start, stop, self.row_chunk_size):
            rows = slice(first, min(first + self.row_chunk_size, stop))
            active = self.report_row_mask[rows]
            if active.any():
                yield rows, active

    def _field_norms(self, prediction=None) -> dict:
        """Compute reference norms, or error norms given a function of row slices."""
        norms = {}
        for field, layout in self.field_layout.items():
            total = np.zeros(self.number_of_snapshots)
            for rows, active in self._blocks(layout["start"], layout["stop"]):
                values = read_snapshot_matrix(self.truth_result, rows=rows)[active].astype(float)
                if prediction is not None:
                    predicted = prediction(rows)[active]
                    if predicted.shape != values.shape:
                        raise ValueError("Prediction and truth blocks have different shapes.")
                    values = predicted - values
                if not np.isfinite(values).all():
                    raise ValueError(f"Nonfinite values on reporting rows of {field!r}.")
                if self.norm == "weighted_l2":
                    weights = self.volume_weights[rows][active]
                    total += np.sum(values**2 * weights[:, None], axis=0)
                else:
                    total = np.maximum(total, np.max(np.abs(values), axis=0))
            norms[field] = np.sqrt(total) if self.norm == "weighted_l2" else total
        return norms

    @staticmethod
    def _global_norm(norms: dict) -> np.ndarray:
        return np.sqrt(sum(values**2 for values in norms.values()))

    def _stats(self, values: np.ndarray) -> dict:
        finite = values[np.isfinite(values)]
        stats = {
            "mean": float(finite.mean()) if finite.size else np.nan,
            "median": float(np.median(finite)) if finite.size else np.nan,
            "max": float(finite.max()) if finite.size else np.nan,
        }
        for q in self.quantiles:
            key = f"q{int(round(q * 100)):02d}"
            stats[key] = float(np.quantile(finite, q)) if finite.size else np.nan
        return stats

    def _errors(self, absolute: np.ndarray, reference: np.ndarray) -> dict:
        relative = np.full_like(absolute, np.nan)
        np.divide(absolute, reference, out=relative, where=reference > self.zero_tolerance)
        return {
            "absolute": absolute,
            "relative": relative,
            "absolute_stats": self._stats(absolute),
            "relative_stats": self._stats(relative),
        }

    def _summarize(self, norms: dict) -> dict:
        # Combine absolute errors before dividing by the global truth norm.
        return {
            "fields": {
                field: self._errors(values, self.truth_norms[field])
                for field, values in norms.items()
            },
            "global": self._errors(self._global_norm(norms), self.global_truth_norm),
        }

    def reconstruction_errors(self, reconstruction: dict) -> dict:
        """Score one memory or HDF5 reconstruction in reference snapshot order."""
        if tuple(reconstruction["shape"]) != tuple(self.truth_result["shape"]):
            raise ValueError("Reconstruction and truth matrices have different shapes.")
        if "snapshot_ids" not in reconstruction:
            raise ValueError("Reconstruction snapshot IDs are required to verify column order.")
        if list(reconstruction["snapshot_ids"]) != list(self.truth_result["snapshot_ids"]):
            raise ValueError("Reconstruction and truth snapshot order differs.")
        norms = self._field_norms(lambda rows: read_snapshot_matrix(reconstruction, rows=rows))
        return self._summarize(norms)

    def analyze_reconstructions(self, reconstruction_results: dict) -> dict:
        """Return a field and global error report for each supplied rank."""
        return {
            rank: self.reconstruction_errors(result)
            for rank, result in sorted(reconstruction_results.items())
        }

    def _projection_coefficients(self, basis, rank):
        """Solve weighted least squares by reducing the augmented matrix in blocks."""
        reduced = np.empty((0, rank + self.number_of_snapshots))
        for rows, active in self._blocks(0, self.number_of_rows):
            modes = basis[rows, :rank][active]
            if not np.isfinite(modes).all():
                raise ValueError("Basis contains nonfinite values on the reporting domain.")
            truth = read_snapshot_matrix(self.truth_result, rows=rows)[active]
            weights = self.volume_weights[rows][active]
            block = np.column_stack((modes, truth)) * np.sqrt(weights[:, None])
            # QR preserves the objective without forming the normal equations.
            reduced = np.linalg.qr(np.vstack((reduced, block)), mode="r")

        # Balance columns before the rank check, then undo the scaling.
        design = reduced[:, :rank]
        scales = np.linalg.norm(design, axis=0)
        if np.any(scales == 0):
            raise ValueError("A basis column vanishes on the reporting domain.")
        scaled, _, dimension, singular = np.linalg.lstsq(
            design / scales, reduced[:, rank:], rcond=None
        )
        if dimension < rank:
            raise ValueError(f"Projection has numerical rank {dimension} below {rank}.")
        return scaled / scales[:, None], float(singular[0] / singular[-1])

    def projection_errors(self, rank: int) -> dict:
        """Score the weighted projection and report the scaled basis condition number."""
        if (
            isinstance(rank, bool)
            or not isinstance(rank, (int, np.integer))
            or not 1 <= rank <= self.trained_rank
        ):
            raise ValueError(f"rank must be in [1, {self.trained_rank}].")
        with self._open_basis() as basis:
            coefficients, condition = self._projection_coefficients(basis, rank)
            norms = self._field_norms(lambda rows: basis[rows, :rank] @ coefficients)
        return {**self._summarize(norms), "condition_number": condition}

    def analyze_projections(self, ranks) -> dict:
        """Score the leading basis columns for each requested rank."""
        return {rank: self.projection_errors(rank) for rank in sorted(ranks)}


class GEIMErrorAnalysis(ErrorAnalysis):
    """Use the basis in a fitted GEIM model without loading the full matrix."""

    def __init__(self, truth_result: dict, model_path: str | Path, *args, **kwargs):
        self.model_path = Path(model_path).expanduser()
        super().__init__(truth_result, *args, **kwargs)

    @contextmanager
    def _open_basis(self):
        with h5py.File(self.model_path, "r") as model:
            basis = model["basis_matrix"]
            if basis.shape[1] != int(model.attrs["trained_rank"]):
                raise ValueError("Basis column count differs from the trained rank.")
            if "field_layout_json" in model.attrs:
                layout = json.loads(model.attrs["field_layout_json"])
                if list(layout) != self.field_paths:
                    raise ValueError("Model and truth field order differs.")
                for field, entry in layout.items():
                    for key in ("start", "stop", "field_type", "region", "number_of_cells"):
                        if entry.get(key) != self.field_layout[field].get(key):
                            raise ValueError(f"Model and truth layouts differ for {field!r}.")
            yield basis


class BasisErrorAnalysis(ErrorAnalysis):
    """Use a dense linear basis in the same physical units and row order as the truth."""

    def __init__(self, truth_result: dict, basis: np.ndarray, **kwargs):
        self.basis = np.asarray(basis, dtype=float)
        super().__init__(truth_result, **kwargs)

    def _open_basis(self):
        return nullcontext(self.basis)
