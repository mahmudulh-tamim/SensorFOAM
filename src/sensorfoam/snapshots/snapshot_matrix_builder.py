"""Build one combined OpenFOAM snapshot matrix in memory or in HDF5.

This file is the numerical half of SensorFOAM.  A snapshot is one simulation
state at one time.  The builder places each snapshot in one *column* of a
matrix, while selected fields are stacked vertically in the rows.  A matrix row
is one degree of freedom: for example pressure at one cell, or the x velocity
component at one cell.

The first supplied snapshot provides reference cell centres and cell volumes.
This assumes selected cases have compatible meshes.  ``fluidfoam`` reads scalar
and vector OpenFOAM fields.  Source case directories are read only; an HDF5
file, if requested, is created only in the configured output directory.

Example:
    builder = SnapshotMatrixBuilder(fields=[{"path": "p"}, {"path": "U"}])
    result = builder.build(training_snapshots, name="training")
    pressure = read_snapshot_matrix(result, rows=slice(0, 1000), columns=0)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def read_snapshot_matrix(
    result: dict[str, object],
    rows: slice | int = slice(None),
    columns: slice | int = slice(None),
) -> np.ndarray:
    """Read a selected matrix slice from a result dictionary.

    Args:
        result: Dictionary returned by :meth:`SnapshotMatrixBuilder.build`.
        rows: Row slice or integer. Rows represent degrees of freedom.
        columns: Column slice or integer. Columns represent snapshots.

    Returns:
        A NumPy array containing the selected values. Requesting a complete
        HDF5 dataset loads that complete dataset into memory.

    Raises:
        ValueError: If the result does not identify a supported storage mode.

    Example:
        first_column = read_snapshot_matrix(result, columns=0)
    """
    if result["storage"] == "memory":
        matrix = result["matrix"]
        assert isinstance(matrix, np.ndarray)
        return matrix[rows, columns]
    if result["storage"] == "hdf5":
        try:
            import h5py
        except ImportError as exc:
            raise RuntimeError("h5py is required to read an HDF5 result.") from exc
        hdf5_path = result["hdf5_path"]
        assert isinstance(hdf5_path, Path)
        # The context manager closes the file immediately after this slice is read.
        with h5py.File(hdf5_path, "r") as hdf5_file:
            return hdf5_file["data"][rows, columns]
    raise ValueError(f"Unknown result storage: {result['storage']!r}")


class SnapshotMatrixBuilder:
    """Read selected fields and assemble a matrix with one snapshot per column.

    The builder has one job: turn supplied snapshot dictionaries into a combined
    matrix.  It does not discover cases or select train/test data; use
    :class:`sensorfoam.SnapshotManager` for that first.  Construction stores only
    settings.  Expensive mesh/field reading and any HDF5 creation happen in
    :meth:`build`.

    Args:
        fields: Nonempty list of dictionaries. Each needs ``path`` (``p`` or
            ``fluid/U``) and may use ``vector_mode`` of ``components`` (default)
            or ``magnitude``.
        storage: ``auto`` (default), ``memory``, or ``hdf5``.
        memory_limit_gb: Configurable safety threshold for automatic selection.
        output_directory: Directory used only when HDF5 is selected.
        dtype: Floating NumPy dtype for all matrix values.
        mesh_time: OpenFOAM time containing ``Cx``, ``Cy``, ``Cz``, and ``V``.
        overwrite: Permit replacing an existing ``name.h5`` file.

    Important result keys returned by :meth:`build`:
        ``storage``, ``matrix``, ``hdf5_path``, ``shape``, ``snapshot_ids``,
        ``field_layout``, ``mesh``, ``volume_weights``, ``region_masks``,
        ``field_masks``, and ``snapshot_mask``.

    Mask metadata has three domains: region_masks has one Boolean value per physical cell shared by fields in a region; field_masks has one Boolean value per physical cell specific to a field; snapshot_mask has one Boolean value per matrix row.

    For each field, effective_cell_mask equals region_masks[region] AND field_masks[field_path]. The builder expands it to matrix rows when constructing snapshot_mask.

    Normal use:
        1. Create a manager and obtain training snapshot dictionaries.
        2. Construct this builder with field dictionaries.
        3. Call :meth:`build` once for training or testing data.

    Example:
        builder = SnapshotMatrixBuilder(fields=[{"path": "p"}, {"path": "U"}])
        result = builder.build(training_snapshots, name="training")
    """

    def __init__(
        self,
        fields: list[dict[str, str]],
        storage: str = "auto",
        memory_limit_gb: float = 100.0,
        output_directory: str | Path = "snapshot_matrices",
        dtype: object = np.float64,
        mesh_time: str = "0",
        overwrite: bool = False,
    ) -> None:
        """Validate and store inexpensive configuration only.

        Args:
            fields: Field dictionaries described in the class documentation.
            storage: Requested storage policy.
            memory_limit_gb: Positive automatic-selection threshold in GiB.
            output_directory: Future HDF5 destination; not created here.
            dtype: Floating dtype used for the matrix.
            mesh_time: Time name for mesh-derived fields.
            overwrite: Whether HDF5 output may replace an existing file.

        Raises:
            ValueError: If important configuration is missing or invalid.
        """
        if not fields:
            raise ValueError("fields must contain at least one field dictionary.")
        if storage not in {"auto", "memory", "hdf5"}:
            raise ValueError("storage must be 'auto', 'memory', or 'hdf5'.")
        if memory_limit_gb <= 0:
            raise ValueError("memory_limit_gb must be positive.")

        self.dtype = np.dtype(dtype)
        if not np.issubdtype(self.dtype, np.floating):
            raise ValueError("dtype must be a floating-point NumPy dtype.")
        if not mesh_time:
            raise ValueError("mesh_time must be a nonempty string.")

        # Copy small dictionaries so later caller changes cannot alter this builder.
        self.fields: list[dict[str, str]] = []
        field_paths: set[str] = set()
        for field in fields:
            if "path" not in field or not field["path"]:
                raise ValueError("Every field dictionary needs a nonempty 'path'.")
            vector_mode = field.get("vector_mode", "components")
            if vector_mode not in {"components", "magnitude"}:
                raise ValueError("vector_mode must be 'components' or 'magnitude'.")
            field_path = field["path"]
            self._split_field_path(field_path)
            if field_path in field_paths:
                raise ValueError(f"Field path appears more than once: {field_path}")
            field_paths.add(field_path)
            self.fields.append({"path": field_path, "vector_mode": vector_mode})

        self.storage = storage
        self.memory_limit_gb = float(memory_limit_gb)
        self.output_directory = Path(output_directory).expanduser()
        self.mesh_time = mesh_time
        self.overwrite = overwrite
        # This is filled during build and lets _read_field check cell counts.
        self._mesh: dict[str | None, dict[str, object]] = {}

    def build(self, snapshots: list[dict[str, object]], name: str) -> dict[str, object]:
        """Build one snapshot matrix and return plain data and metadata.

        The first snapshot's case is the mesh reference.  First, the builder
        reads mesh data and one field from the first snapshot to calculate row
        ranges.  It then fills the matrix one column at a time.  This column-wise
        algorithm is shared by memory and HDF5 storage.

        Args:
            snapshots: Nonempty list returned by ``SnapshotManager.create_split``.
            name: Label for logs and the HDF5 filename ``name.h5``.

        Returns:
            Dictionary with these keys:
            ``storage``: ``memory`` or ``hdf5`` after automatic selection.
            ``matrix``: NumPy array for memory results, otherwise ``None``.
            ``hdf5_path``: Closed HDF5 path for disk results, otherwise ``None``.
            ``shape``: ``(degrees_of_freedom, number_of_snapshots)``.
            ``snapshot_ids``: IDs in matrix-column order.
            ``field_layout``: Per-field row ranges and interpretation metadata.
            ``mesh``: Centroids, volumes, and cell count for each region.
            ``volume_weights``: One cell-volume value for every matrix row.
            ``region_masks``: Boolean physical-cell masks keyed by mesh region.
            ``field_masks``: Boolean physical-cell masks keyed by field path.
                Each has shape ``(number_of_cells,)`` and uses True for active
                cells.
            ``snapshot_mask``: Boolean matrix-row mask obtained by expanding
                ``region_mask & field_mask`` for every field.

            ``region_masks`` describe physical cells by region. ``field_masks``
            describe physical cells by field. ``snapshot_mask`` describes matrix
            rows. For vector components, physical ``[T, F, T]`` expands to matrix
            rows ``[T, F, T, T, F, T, T, F, T]`` for the Ux, Uy, and Uz blocks.

        Raises:
            ValueError: If snapshots are empty, malformed, or field sizes differ.
            RuntimeError: If OpenFOAM mesh/field data cannot be read.
            FileExistsError: If an HDF5 destination exists without overwrite.
        """
        if not snapshots:
            raise ValueError("snapshots must be a nonempty list.")
        if not name or Path(name).name != name:
            raise ValueError("name must be a nonempty filename label without directories.")
        for snapshot in snapshots:
            for required_key in ("case_path", "time_name", "snapshot_id"):
                if required_key not in snapshot:
                    raise ValueError(f"Snapshot is missing required key '{required_key}'.")

        # The reference case gives centroids and volumes for every requested region.
        self._mesh = self._read_mesh(snapshots[0])
        field_layout, volume_weights = self._build_field_layout(snapshots[0])
        total_degrees_of_freedom = volume_weights.size

        # Start with every cell active; users can later replace region masks.
        region_masks = {
            region: np.ones(int(mesh_data["number_of_cells"]), dtype=bool)
            for region, mesh_data in self._mesh.items()
        }
        # Field masks also describe physical cells.  They start fully active
        # and combine with the coarse region mask when matrix rows are masked.
        field_masks = {
            field_path: np.ones(int(layout["number_of_cells"]), dtype=bool)
            for field_path, layout in field_layout.items()
        }
        snapshot_mask = self._build_snapshot_mask(
            region_masks, field_masks, field_layout, total_degrees_of_freedom
        )
        number_of_snapshots = len(snapshots)
        matrix_shape = (total_degrees_of_freedom, number_of_snapshots)

        # NumPy uses a fixed number of bytes for every matrix entry. For float64
        # each number uses 8 bytes, so rows * columns * itemsize estimates matrix RAM.
        bytes_per_number = self.dtype.itemsize
        matrix_bytes = total_degrees_of_freedom * number_of_snapshots * bytes_per_number
        one_snapshot_bytes = total_degrees_of_freedom * bytes_per_number
        estimated_peak_bytes = matrix_bytes + 2 * one_snapshot_bytes
        memory_limit_bytes = int(self.memory_limit_gb * 1024**3)

        # This threshold is a user-controlled safety policy, not a measurement of RAM.
        selected_storage = self.storage
        if self.storage == "auto":
            selected_storage = "memory" if estimated_peak_bytes <= memory_limit_bytes else "hdf5"
        if self.storage == "memory" and estimated_peak_bytes > memory_limit_bytes:
            logger.warning("Forced memory mode exceeds its safety threshold: %d > %d bytes.", estimated_peak_bytes, memory_limit_bytes)
        logger.info(
            "Building %s matrix with shape %s; matrix=%d bytes; peak=%d bytes; limit=%d bytes; storage=%s.",
            name, matrix_shape, matrix_bytes, estimated_peak_bytes, memory_limit_bytes, selected_storage,
        )

        if selected_storage == "memory":
            matrix = self._build_in_memory(snapshots, field_layout, total_degrees_of_freedom)
            hdf5_path: Path | None = None
        else:
            matrix = None
            hdf5_path = self._build_hdf5(
                snapshots, name, field_layout, volume_weights, total_degrees_of_freedom
            )

        # A plain dictionary keeps the completed result easy to inspect and explain.
        return {
            "storage": selected_storage,
            "matrix": matrix,
            "hdf5_path": hdf5_path,
            "shape": matrix_shape,
            "snapshot_ids": [str(snapshot["snapshot_id"]) for snapshot in snapshots],
            "field_layout": field_layout,
            "mesh": self._mesh,
            "volume_weights": volume_weights,
            "region_masks": region_masks,
            "field_masks": field_masks,
            "snapshot_mask": snapshot_mask,
        }

    def _read_mesh(self, reference_snapshot: dict[str, object]) -> dict[str | None, dict[str, object]]:
        """Read reference cell centres and volumes for every requested region.

        ``Cx``, ``Cy``, and ``Cz`` are one-dimensional coordinate arrays. They
        are stacked into centroids with shape ``(number_of_cells, 3)``. ``V`` is
        a one-dimensional volume array of the same length. ``None`` is the mesh
        dictionary key for fields in OpenFOAM's default region.

        Args:
            reference_snapshot: First snapshot dictionary passed to :meth:`build`.

        Returns:
            A mesh dictionary with ``centroids``, ``volumes``, and
            ``number_of_cells`` for each requested region.

        Raises:
            RuntimeError: If fluidfoam cannot read a required mesh field or mesh
                arrays are incompatible, nonfinite, or have nonpositive volumes.
        """
        try:
            import fluidfoam
        except ImportError as exc:
            raise RuntimeError("fluidfoam is required to read OpenFOAM mesh data.") from exc

        case_path = reference_snapshot["case_path"]
        assert isinstance(case_path, Path)
        requested_regions = []
        for field in self.fields:
            region, _ = self._split_field_path(field["path"])
            if region not in requested_regions:
                requested_regions.append(region)

        mesh: dict[str | None, dict[str, object]] = {}
        for region in requested_regions:
            # Read the four mesh-derived arrays from the original reference case.
            values: dict[str, np.ndarray] = {}
            for mesh_field in ("Cx", "Cy", "Cz", "V"):
                try:
                    # Most fluidfoam versions expose readscalar here. The fallback
                    # keeps compatibility with versions where it lives in readof.
                    if hasattr(fluidfoam, "readscalar"):
                        raw_values = fluidfoam.readscalar(str(case_path), self.mesh_time, mesh_field, region=region)
                    else:
                        raw_values = fluidfoam.readof.readscalar(path=str(case_path), time_name=self.mesh_time, name=mesh_field, region=region)
                    values[mesh_field] = np.asarray(raw_values, dtype=self.dtype)
                except Exception as exc:
                    raise RuntimeError(
                        f"Could not read mesh field '{mesh_field}' from case '{case_path}', "
                        f"region {region!r}, mesh_time '{self.mesh_time}'."
                    ) from exc

            # Combine separate coordinates into one row-per-cell position array.
            centroids = np.column_stack((values["Cx"], values["Cy"], values["Cz"]))
            volumes = values["V"]
            number_of_cells = centroids.shape[0]
            # A zero-row matrix cannot represent a physical cell field or HDF5 chunk.
            if number_of_cells == 0:
                raise RuntimeError(f"Mesh region {region!r} contains no cells.")
            if volumes.shape != (number_of_cells,):
                raise RuntimeError(
                    f"Mesh volumes for region {region!r} have shape {volumes.shape}; "
                    f"expected ({number_of_cells},)."
                )
            if not np.all(np.isfinite(centroids)) or not np.all(np.isfinite(volumes)):
                raise RuntimeError(f"Mesh data for region {region!r} contains nonfinite values.")
            if np.any(volumes <= 0):
                raise RuntimeError(f"Mesh volumes for region {region!r} must all be positive.")
            mesh[region] = {
                "centroids": centroids,
                "volumes": volumes,
                "number_of_cells": number_of_cells,
            }
            logger.info("Reference region %r contains %d cells.", region, number_of_cells)
        return mesh

    def _build_field_layout(
        self, first_snapshot: dict[str, object]
    ) -> tuple[dict[str, dict[str, object]], np.ndarray]:
        """Calculate field row ranges, types, and matching volume weights.

        Each layout entry identifies scalar, vector-component, or vector-magnitude
        rows. A vector magnitude has one value per cell but remains visibly
        different from an original scalar field through field_type metadata.

        Args:
            first_snapshot: Snapshot used to determine each field's raw type.

        Returns:
            (field_layout, volume_weights), with weight shape
            (total_degrees_of_freedom,).
        """
        field_layout: dict[str, dict[str, object]] = {}
        weight_parts: list[np.ndarray] = []
        next_row = 0

        for field_configuration in self.fields:
            field_path = field_configuration["path"]
            region, field_name = self._split_field_path(field_path)
            field_values, field_type = self._read_field(first_snapshot, field_configuration)
            mesh_region = self._mesh[region]
            number_of_cells = int(mesh_region["number_of_cells"])

            if field_type == "scalar":
                number_of_components = 1
                components = ["scalar"]
                # Scalar rows have one physical cell volume per matrix row.
                field_weights = np.asarray(mesh_region["volumes"])
            elif field_type == "vector_magnitude":
                number_of_components = 1
                components = ["magnitude"]
                # A magnitude also has one value and one volume per physical cell.
                field_weights = np.asarray(mesh_region["volumes"])
            elif field_type == "vector_components":
                number_of_components = 3
                components = ["x", "y", "z"]
                # Repeat volumes because each cell contributes x, y, and z rows.
                field_weights = np.tile(np.asarray(mesh_region["volumes"]), 3)
            else:
                raise ValueError(f"Unsupported field type for '{field_path}': {field_type}")

            number_of_rows = field_values.size
            expected_rows = number_of_cells * number_of_components
            if number_of_rows != expected_rows:
                raise ValueError(
                    f"Field '{field_path}' produced {number_of_rows} values; expected {expected_rows}."
                )
            field_layout[field_path] = {
                "start": next_row,
                "stop": next_row + number_of_rows,
                "number_of_rows": number_of_rows,
                "number_of_cells": number_of_cells,
                "field_type": field_type,
                "vector_mode": field_configuration["vector_mode"],
                "number_of_components": number_of_components,
                "components": components,
                "region": region,
                "field_name": field_name,
            }
            weight_parts.append(field_weights)
            next_row += number_of_rows

        return field_layout, np.concatenate(weight_parts).astype(self.dtype, copy=False)

    def _read_field(
        self, snapshot: dict[str, object], field_configuration: dict[str, str]
    ) -> tuple[np.ndarray, str]:
        """Read one field as a flat vector and identify its physical field type.

        Scalar data has shape (number_of_cells,) and returns field_type scalar.
        Vector data has shape (3, number_of_cells). Magnitude mode returns one
        value per cell and field_type vector_magnitude. Component mode keeps the
        ordering [Ux for all cells, Uy for all cells, Uz for all cells] and
        returns field_type vector_components.

        Args:
            snapshot: One manager snapshot dictionary.
            field_configuration: Stored path and vector_mode dictionary.

        Returns:
            (field_values, field_type), where field_values has shape (n_cells,)
            or (3 * n_cells,).

        Raises:
            RuntimeError: If fluidfoam cannot read the requested field.
            ValueError: If field data has an unsupported shape or cell count.
        """
        try:
            import fluidfoam
        except ImportError as exc:
            raise RuntimeError("fluidfoam is required to read OpenFOAM fields.") from exc

        field_path = field_configuration["path"]
        region, field_name = self._split_field_path(field_path)
        case_path = snapshot["case_path"]
        time_name = snapshot["time_name"]
        assert isinstance(case_path, Path)
        assert isinstance(time_name, str)

        try:
            field_values = np.asarray(
                fluidfoam.readfield(path=str(case_path), time_name=time_name, name=field_name, region=region)
            )
        except Exception as exc:
            raise RuntimeError(
                f"Could not read field '{field_path}' for snapshot '{snapshot['snapshot_id']}' "
                f"from case '{case_path}' at time '{time_name}'."
            ) from exc

        number_of_cells = int(self._mesh[region]["number_of_cells"])
        if field_values.ndim == 1:
            if field_values.shape != (number_of_cells,):
                raise ValueError(
                    f"Scalar field '{field_path}' in snapshot '{snapshot['snapshot_id']}' has "
                    f"shape {field_values.shape}; expected ({number_of_cells},)."
                )
            return field_values.astype(self.dtype, copy=False), "scalar"
        if field_values.ndim == 2:
            expected_shape = (3, number_of_cells)
            if field_values.shape != expected_shape:
                raise ValueError(
                    f"Vector field '{field_path}' in snapshot '{snapshot['snapshot_id']}' has "
                    f"shape {field_values.shape}; expected {expected_shape}."
                )
            if field_configuration["vector_mode"] == "magnitude":
                # One Euclidean magnitude per cell: sqrt(Ux**2 + Uy**2 + Uz**2).
                return np.linalg.norm(field_values, axis=0).astype(self.dtype, copy=False), "vector_magnitude"
            # fluidfoam rows are x, y, z; C order keeps each component block together.
            return field_values.reshape(-1, order="C").astype(self.dtype, copy=False), "vector_components"
        raise ValueError(
            f"Field '{field_path}' in snapshot '{snapshot['snapshot_id']}' has unsupported "
            f"shape {field_values.shape}; expected (n_cells,) or (3, n_cells)."
        )

    def _build_one_snapshot_vector(
        self,
        snapshot: dict[str, object],
        field_layout: dict[str, dict[str, object]],
        total_degrees_of_freedom: int,
    ) -> np.ndarray:
        """Build one complete matrix column using the shared field-reading logic.

        Args:
            snapshot: Snapshot dictionary that becomes one matrix column.
            field_layout: Row ranges calculated from the reference snapshot.
            total_degrees_of_freedom: Required output-vector length.

        Returns:
            One-dimensional array with shape ``(total_degrees_of_freedom,)``.

        Raises:
            ValueError: If a later snapshot's field cannot fit its reference rows
                or changes physical type from the reference snapshot.
        """
        snapshot_vector = np.empty(total_degrees_of_freedom, dtype=self.dtype)
        for field_configuration in self.fields:
            field_path = field_configuration["path"]
            field_values, field_type = self._read_field(snapshot, field_configuration)
            layout = field_layout[field_path]
            if field_type != layout["field_type"]:
                raise ValueError(
                    f"Field '{field_path}' in snapshot '{snapshot['snapshot_id']}' was read as "
                    f"'{field_type}', but the reference layout requires '{layout['field_type']}'."
                )
            start = int(layout["start"])
            stop = int(layout["stop"])
            if field_values.size != stop - start:
                raise ValueError(
                    f"Field '{field_path}' in snapshot '{snapshot['snapshot_id']}' has "
                    f"{field_values.size} values; reference layout requires {stop - start}."
                )
            snapshot_vector[start:stop] = field_values
        return snapshot_vector

    def _build_snapshot_mask(
        self,
        region_masks: dict[str | None, np.ndarray],
        field_masks: dict[str, np.ndarray],
        field_layout: dict[str, dict[str, object]],
        total_degrees_of_freedom: int,
    ) -> np.ndarray:
        """Build a matrix-row mask from region and field physical-cell masks.

        The region mask AND field mask produces the effective physical-cell mask,
        which becomes the matrix-row mask. Scalars and stored vector magnitudes
        use one copy. Vector components use np.tile(effective_cell_mask, 3)
        because their rows are [Ux block | Uy block | Uz block].

        Args:
            region_masks: Boolean one-dimensional physical-cell masks by region.
            field_masks: Boolean one-dimensional physical-cell masks by field.
            field_layout: Matrix row ranges and field-type metadata.
            total_degrees_of_freedom: Length of the complete matrix-row mask.

        Returns:
            Boolean array with shape (total_degrees_of_freedom,).

        Raises:
            ValueError: If effective physical-cell masks cannot fill field rows.
        """
        snapshot_mask = np.empty(total_degrees_of_freedom, dtype=bool)
        for field_path, layout in field_layout.items():
            region = layout["region"]
            number_of_cells = int(layout["number_of_cells"])
            expected_shape = (number_of_cells,)
            if region not in region_masks:
                raise ValueError(f"Missing region mask for {region!r}.")
            if field_path not in field_masks:
                raise ValueError(f"Missing field mask for '{field_path}'.")
            region_mask = np.asarray(region_masks[region], dtype=bool)
            field_mask = np.asarray(field_masks[field_path], dtype=bool)
            if region_mask.shape != expected_shape:
                raise ValueError(
                    f"Region mask for {region!r} has shape {region_mask.shape}; "
                    f"expected {expected_shape}."
                )
            if field_mask.shape != expected_shape:
                raise ValueError(
                    f"Field mask for '{field_path}' has shape {field_mask.shape}; "
                    f"expected {expected_shape}."
                )

            # Both masks operate on physical cells. True means active, so
            # their intersection is this field's effective active cell domain.
            effective_cell_mask = region_mask & field_mask
            start = int(layout["start"])
            stop = int(layout["stop"])

            # Every physical cell appears once in each x, y, and z row block.
            if layout["field_type"] == "vector_components":
                matrix_row_mask = np.tile(effective_cell_mask, 3)
            else:
                matrix_row_mask = effective_cell_mask
            if matrix_row_mask.shape != (stop - start,):
                raise ValueError(
                    f"Matrix-row mask for field '{field_path}' has shape "
                    f"{matrix_row_mask.shape}; expected ({stop - start},)."
                )
            snapshot_mask[start:stop] = matrix_row_mask
        return snapshot_mask

    def mask_mesh_zones(
        self,
        result: dict[str, object],
        region_masks: dict[str | None, np.ndarray],
    ) -> np.ndarray:
        """Update cell masks and rebuild the Boolean mask aligned with matrix rows.

        The method only marks active matrix rows. It never changes an in-memory
        matrix or HDF5 values, and it never removes rows.

        Args:
            result: Dictionary returned by build, including mesh and mask keys.
            region_masks: Replacement Boolean masks for one or more mesh regions.

        Returns:
            Rebuilt Boolean snapshot_mask with one value per matrix row.

        Raises:
            ValueError: If result metadata or a supplied region mask is invalid.
        """
        required_keys = {"mesh", "field_layout", "shape", "region_masks", "field_masks", "snapshot_mask"}
        missing_keys = required_keys - set(result)
        if missing_keys:
            raise ValueError(f"Result is missing mask metadata: {sorted(missing_keys)}")

        mesh = result["mesh"]
        existing_masks = result["region_masks"]
        field_masks = result["field_masks"]
        field_layout = result["field_layout"]
        shape = result["shape"]
        if not isinstance(mesh, dict) or not isinstance(existing_masks, dict):
            raise ValueError("Result mesh and region_masks must be dictionaries.")
        if not isinstance(field_layout, dict) or not isinstance(shape, tuple):
            raise ValueError("Result field_layout and shape are invalid.")

        # Start from copies so unspecified regions retain their existing selection.
        updated_masks = {
            region: np.asarray(mask, dtype=bool).copy()
            for region, mask in existing_masks.items()
        }
        for region, mask in region_masks.items():
            if region not in mesh:
                raise ValueError(f"Unknown mesh region for mask: {region!r}")
            number_of_cells = int(mesh[region]["number_of_cells"])
            converted_mask = np.asarray(mask, dtype=bool)
            if converted_mask.shape != (number_of_cells,):
                raise ValueError(
                    f"Mask for region {region!r} has shape {converted_mask.shape}; "
                    f"expected ({number_of_cells},)."
                )
            updated_masks[region] = converted_mask.copy()

        total_degrees_of_freedom = int(shape[0])
        snapshot_mask = self._build_snapshot_mask(
            updated_masks, field_masks, field_layout, total_degrees_of_freedom
        )
        result["region_masks"] = updated_masks
        result["snapshot_mask"] = snapshot_mask
        return snapshot_mask

    def mask_fields(
        self,
        result: dict[str, object],
        field_masks: dict[str, np.ndarray],
    ) -> np.ndarray:
        """Replace field physical-cell masks and rebuild snapshot_mask.

        The region mask AND field mask determines the effective physical-cell
        mask. The builder expands that result to matrix rows; vector components
        repeat it for [Ux block | Uy block | Uz block]. The numerical NumPy or
        HDF5 matrix is never modified: only mask metadata changes.

        Args:
            result: Builder result with field_layout, shape, region_masks,
                field_masks, and snapshot_mask.
            field_masks: Replacement masks keyed by field path. Each supplied
                mask must have shape (number_of_cells,), not
                (number_of_rows,).

        Returns:
            Rebuilt Boolean snapshot_mask with one value per matrix row.

        Raises:
            ValueError: If metadata is invalid, a field is unknown, or a mask
                does not match physical-cell shape.
        """
        required = {"field_layout", "shape", "region_masks", "field_masks", "snapshot_mask"}
        missing = required - set(result)
        if missing:
            raise ValueError(f"Result is missing mask metadata: {sorted(missing)}")
        layout = result["field_layout"]
        existing_field_masks = result["field_masks"]
        existing_region_masks = result["region_masks"]
        if not isinstance(layout, dict) or not isinstance(existing_field_masks, dict):
            raise ValueError("Result field_layout and field_masks must be dictionaries.")
        if not isinstance(existing_region_masks, dict) or not isinstance(result["shape"], tuple):
            raise ValueError("Result region_masks and shape are invalid.")
        if np.asarray(result["snapshot_mask"], dtype=bool).shape != (int(result["shape"][0]),):
            raise ValueError("Result snapshot_mask must contain one value per matrix row.")
        for existing_field_path, layout_entry in layout.items():
            if existing_field_path not in existing_field_masks:
                raise ValueError(f"Result is missing field mask: '{existing_field_path}'.")
            region = layout_entry["region"]
            if region not in existing_region_masks:
                raise ValueError(f"Result is missing region mask for {region!r}.")
            expected_shape = (int(layout_entry["number_of_cells"]),)
            existing_field_mask = np.asarray(
                existing_field_masks[existing_field_path], dtype=bool
            )
            existing_region_mask = np.asarray(
                existing_region_masks[region], dtype=bool
            )
            if existing_field_mask.shape != expected_shape:
                raise ValueError(
                    f"Existing field mask for '{existing_field_path}' has shape "
                    f"{existing_field_mask.shape}; expected {expected_shape}."
                )
            if existing_region_mask.shape != expected_shape:
                raise ValueError(
                    f"Existing region mask for {region!r} has shape "
                    f"{existing_region_mask.shape}; expected {expected_shape}."
                )
        updated = {name: np.asarray(mask, dtype=bool).copy()
                   for name, mask in existing_field_masks.items()}
        for field_path, mask in field_masks.items():
            if field_path not in layout:
                raise ValueError(f"Unknown field for mask: {field_path!r}")
            cells = int(layout[field_path]["number_of_cells"])
            converted = np.asarray(mask, dtype=bool)
            if converted.shape != (cells,):
                raise ValueError(
                    f"Mask for field '{field_path}' has shape {converted.shape}; "
                    f"expected ({cells},)."
                )
            updated[field_path] = converted.copy()
        result["field_masks"] = updated
        result["snapshot_mask"] = self._build_snapshot_mask(
            result["region_masks"], updated, layout, int(result["shape"][0])
        )
        return result["snapshot_mask"]

    def _build_in_memory(
        self,
        snapshots: list[dict[str, object]],
        field_layout: dict[str, dict[str, object]],
        total_degrees_of_freedom: int,
    ) -> np.ndarray:
        """Allocate and fill a NumPy snapshot matrix one column at a time.

        Args:
            snapshots: Ordered snapshot dictionaries.
            field_layout: Combined-matrix row ranges.
            total_degrees_of_freedom: Number of matrix rows.

        Returns:
            NumPy array with shape ``(total_degrees_of_freedom, len(snapshots))``.
        """
        matrix = np.empty((total_degrees_of_freedom, len(snapshots)), dtype=self.dtype)

        # The matrix is filled one column at a time. Each column is one OpenFOAM
        # snapshot; within it, fields occupy consecutive rows. The same column
        # algorithm is used by HDF5 so large data never needs a RAM matrix.
        for snapshot_index, snapshot in enumerate(snapshots):
            matrix[:, snapshot_index] = self._build_one_snapshot_vector(
                snapshot, field_layout, total_degrees_of_freedom
            )
            self._log_progress(snapshot_index, len(snapshots), snapshot)
        return matrix

    def _build_hdf5(
        self,
        snapshots: list[dict[str, object]],
        name: str,
        field_layout: dict[str, dict[str, object]],
        volume_weights: np.ndarray,
        total_degrees_of_freedom: int,
    ) -> Path:
        """Write a snapshot matrix to ``output_directory/name.h5`` column by column.

        HDF5 is useful when the full matrix would be unsafe to keep in RAM. This
        method holds one field array and one complete snapshot vector at a time,
        writes that vector into one ``/data`` column, then continues.

        Args:
            snapshots: Ordered snapshot dictionaries.
            name: Valid filename label without a directory component.
            field_layout: Row-range dictionary stored as JSON metadata.
            volume_weights: One-dimensional weights matching matrix rows.
            total_degrees_of_freedom: Number of rows in the dataset.

        Returns:
            The HDF5 path after the file has been safely closed.

        Raises:
            FileExistsError: If the destination exists and overwrite is false.
            RuntimeError: If h5py is unavailable.
        """
        try:
            import h5py
        except ImportError as exc:
            raise RuntimeError("h5py is required for HDF5 storage.") from exc

        # Create output only after HDF5 was actually selected.
        self.output_directory.mkdir(parents=True, exist_ok=True)
        output_path = self.output_directory / f"{name}.h5"
        if output_path.exists() and not self.overwrite:
            raise FileExistsError(f"HDF5 file already exists: {output_path}")

        matrix_shape = (total_degrees_of_freedom, len(snapshots))
        with h5py.File(output_path, "w") as hdf5_file:
            dataset = hdf5_file.create_dataset(
                "data",
                shape=matrix_shape,
                dtype=self.dtype,
                chunks=(min(total_degrees_of_freedom, 65_536), 1),
            )

            # Store simple portable metadata, never Python objects or pickles.
            hdf5_file.attrs["matrix_orientation"] = "degrees_of_freedom_by_snapshots"
            hdf5_file.attrs["field_layout_json"] = json.dumps(field_layout)
            hdf5_file.create_dataset(
                "snapshot_ids",
                data=np.asarray([str(snapshot["snapshot_id"]) for snapshot in snapshots], dtype=h5py.string_dtype()),
            )
            metadata_group = hdf5_file.create_group("metadata")
            metadata_group.create_dataset("volume_weights", data=volume_weights)
            mesh_group = metadata_group.create_group("mesh")
            # Indexed names cannot collide with any user-provided region name.
            for region_index, (region, mesh_data) in enumerate(self._mesh.items()):
                region_group = mesh_group.create_group(f"region_{region_index:03d}")
                region_group.attrs["is_default_region"] = region is None
                region_group.attrs["region_name"] = "" if region is None else region
                region_group.create_dataset("centroids", data=mesh_data["centroids"])
                region_group.create_dataset("volumes", data=mesh_data["volumes"])

            # Write each complete snapshot vector into exactly one HDF5 column.
            for snapshot_index, snapshot in enumerate(snapshots):
                dataset[:, snapshot_index] = self._build_one_snapshot_vector(
                    snapshot, field_layout, total_degrees_of_freedom
                )
                self._log_progress(snapshot_index, len(snapshots), snapshot)
        return output_path

    @staticmethod
    def _split_field_path(field_path: str) -> tuple[str | None, str]:
        """Split ``field`` or ``region/field`` into a region and field name.

        Args:
            field_path: A default-region path such as ``U`` or a named-region
                path such as ``fluid/U``.

        Returns:
            ``(None, "U")`` for a default field or ``("fluid", "U")`` for a
            named-region field.

        Raises:
            ValueError: If the path is empty or does not have one or two parts.
        """
        parts = field_path.split("/")
        if len(parts) == 1 and parts[0]:
            return None, parts[0]
        if len(parts) == 2 and all(parts):
            return parts[0], parts[1]
        raise ValueError("Field path must be 'field' or 'region/field'.")

    @staticmethod
    def _log_progress(
        snapshot_index: int, number_of_snapshots: int, snapshot: dict[str, object]
    ) -> None:
        """Log compact progress without producing a message for every field value.

        Args:
            snapshot_index: Zero-based matrix column currently completed.
            number_of_snapshots: Total number of matrix columns.
            snapshot: Snapshot dictionary used only for its readable ID.
        """
        if snapshot_index == 0 or snapshot_index == number_of_snapshots - 1 or (snapshot_index + 1) % 10 == 0:
            logger.info(
                "Built snapshot %d/%d: %s",
                snapshot_index + 1,
                number_of_snapshots,
                snapshot["snapshot_id"],
            )
