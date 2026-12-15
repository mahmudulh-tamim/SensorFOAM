"""Measurements on OpenFOAM fields, shared by GEIM and DGEIM.

A sensor describes *what* to measure. Its location is a zero-based cell
index in the field's region. The model selects those locations separately.

    thermometer = Sensor(train, "T", {"type": "gaussian", "sigma": 0.05})
    history = thermometer.measure(train["matrix"], cells=12)
    readings = thermometer.measure(train["matrix"], cells=[12, 30], column=0)
"""

from __future__ import annotations

import numpy as np


class Sensor:
    """Read one field from a state vector or a matrix of snapshot columns.

    Pass a snapshot builder result for the field layout and mesh. Only the
    geometry and row positions are retained. The same sensor can then read
    snapshots, residuals or basis vectors with that layout.

    The default is a point reading for scalar fields and stored speeds, or
    a magnitude reading for three stored velocity components. A volume average
    needs a radius. A Gaussian average needs a standard deviation (sigma).
    Both lengths use the same units as the mesh coordinates.
    """

    def __init__(self, result: dict, field: str, definition: dict | None = None):
        if field not in result["field_layout"]:
            raise ValueError(f"Unknown sensor field {field!r}.")
        layout = result["field_layout"][field]
        self.field = field
        self.rows = slice(layout["start"], layout["stop"])
        self.n_cells = int(layout["number_of_cells"])
        self.field_type = layout["field_type"]
        self.mesh = result["mesh"][layout["region"]]

        self.definition = dict(definition or {})
        default = "vector_magnitude" if self.field_type == "vector_components" else "point"
        self.kind = self.definition.get("type", default)
        self.definition["type"] = self.kind
        self._validate()

    def _validate(self):
        """Catch incompatible sensor and field choices before fitting a model."""
        if self.kind == "vector_magnitude":
            if self.field_type not in ("vector_components", "vector_magnitude"):
                raise ValueError(f"Vector-magnitude sensor for {self.field!r} requires a vector field.")
            return

        if self.kind not in ("point", "volume_average", "gaussian"):
            raise ValueError(f"Unknown sensor type {self.kind!r} for {self.field!r}.")
        label = self.kind.replace("_", "-").capitalize()
        if self.field_type not in ("scalar", "vector_magnitude"):
            raise ValueError(f"{label} sensor for {self.field!r} needs a scalar or stored magnitude.")
        if self.kind == "point":
            return

        parameter = "radius" if self.kind == "volume_average" else "sigma"
        length = self.definition.get(parameter)
        if (
            isinstance(length, bool)
            or not isinstance(length, (int, float, np.integer, np.floating))
            or not np.isfinite(length)
            or length <= 0
        ):
            raise ValueError(f"{label} sensor for {self.field!r} needs a positive finite {parameter}.")
        self.definition[parameter] = float(length)  # Keep saved model metadata JSON-compatible.
        volumes = np.asarray(self.mesh.get("volumes"), dtype=float)
        if volumes.shape != (self.n_cells,) or not np.all(np.isfinite(volumes) & (volumes > 0)):
            raise ValueError(f"{label} sensor for {self.field!r} needs positive finite cell volumes.")
        centers = np.asarray(self.mesh.get("centroids"), dtype=float)
        if centers.shape != (self.n_cells, 3) or not np.all(np.isfinite(centers)):
            raise ValueError(f"{label} sensor for {self.field!r} needs one 3D center per cell.")
        self.centers = centers
        self.volumes = volumes

    def _weights(self, cell: int) -> np.ndarray:
        """Compute weights for one center at a time to keep memory linear."""
        distance = np.linalg.norm(self.centers - self.centers[cell], axis=1)
        if self.kind == "volume_average":
            kernel = distance < self.definition["radius"]
        else:
            kernel = np.exp(-0.5 * (distance / self.definition["sigma"]) ** 2)

        # A larger cell represents more of the physical domain.
        weights = self.volumes * kernel
        return weights / weights.sum()

    def measure(self, matrix, cells, *, column: int | None = None):
        """Evaluate one cell or a list of candidate cells in the supplied order.

        Pass the full state as a vector, a NumPy matrix or an open HDF5
        dataset. A single cell returns one value per snapshot. A list gives
        one row per cell. Selecting a column removes the snapshot dimension.
        Placement masks limit the centers chosen by a model. The averaging
        footprint still includes all nearby cells.
        """
        indices = np.asarray(cells)
        if indices.ndim > 1 or indices.dtype.kind not in "iu":
            raise ValueError("cells must be an integer or a one-dimensional list of integers.")
        if np.any(indices < 0) or np.any(indices >= self.n_cells):
            raise ValueError(f"Cell index outside field {self.field!r}.")
        if matrix.ndim not in (1, 2) or matrix.shape[0] < self.rows.stop:
            raise ValueError(f"Expected a state vector or matrix containing field {self.field!r}.")
        if column is not None and matrix.ndim != 2:
            raise ValueError("Select a column only when passing a matrix.")

        # A single point needs just one row, even in a large HDF5 field.
        if indices.ndim == 0 and self.kind == "point":
            row = self.rows.start + int(indices)
            return matrix[row] if column is None else matrix[row, column]

        # Slice out just this field. Training reads one HDF5 column at a time.
        if column is None:
            values = matrix[self.rows]
        else:
            values = matrix[self.rows, column]

        if self.field_type == "vector_components":
            # The builder stores three consecutive blocks of cell values.
            x, y, z = np.split(values, 3)
            return np.sqrt(x[indices]**2 + y[indices]**2 + z[indices]**2)
        if self.kind in ("point", "vector_magnitude"):
            return values[indices]

        if indices.ndim == 0:
            return self._weights(int(indices)) @ values
        return np.array([self._weights(cell) @ values for cell in indices])


def make_sensors(result: dict, fields: list[str], definitions: dict) -> dict[str, Sensor]:
    """Set up one measurement rule per observable field, including defaults."""
    unknown = set(definitions) - set(fields)
    if unknown:
        raise ValueError(f"sensor_definitions has non-observable fields: {sorted(unknown)}")
    return {field: Sensor(result, field, definitions.get(field)) for field in fields}
