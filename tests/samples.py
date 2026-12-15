"""Small scalar snapshots for checking the algorithms by hand."""

import numpy as np


def scalar_snapshots(matrix, fields=("T", "p")):
    """Give each field the same line of cells with volumes 1, 2, ... ."""
    matrix = np.asarray(matrix, dtype=float)
    rows, columns = matrix.shape
    cells = rows // len(fields)
    assert cells * len(fields) == rows
    volumes = np.arange(1, cells + 1, dtype=float)
    centers = np.zeros((cells, 3))
    centers[:, 0] = np.arange(cells)
    layout = {}
    for index, field in enumerate(fields):
        layout[field] = {
            "start": index * cells,
            "stop": (index + 1) * cells,
            "number_of_cells": cells,
            "number_of_rows": cells,
            "field_type": "scalar",
            "vector_mode": "components",
            "region": None,
        }
    mesh = {"centroids": centers, "volumes": volumes, "number_of_cells": cells}
    return {
        "storage": "memory",
        "matrix": matrix,
        "hdf5_path": None,
        "shape": matrix.shape,
        "snapshot_ids": [f"case/{i + 1}" for i in range(columns)],
        "field_layout": layout,
        "mesh": {None: mesh},
        "volume_weights": np.tile(volumes, len(fields)),
        "region_masks": {None: np.ones(cells, dtype=bool)},
        "field_masks": {field: np.ones(cells, dtype=bool) for field in fields},
        "snapshot_mask": np.ones(rows, dtype=bool),
    }
