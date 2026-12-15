# SensorFOAM: Sensor Selection and Data Assimilation in OpenFOAM

SensorFOAM is a small Python package for reading a collection of OpenFOAM
simulation snapshots and placing them in one matrix. It is deliberately
read-only: it never changes, copies, links, or writes inside your OpenFOAM case
directories.

## What is a snapshot?

A snapshot is one OpenFOAM case at one numerical time directory. For example,
`case_001/0.5` is the state of case `case_001` at time `0.5`. SensorFOAM turns
each snapshot into one matrix column. A row is one degree of freedom, such as
pressure at one mesh cell or the x velocity component at one mesh cell.

## Expected case layout

The source directory contains immediate-child OpenFOAM cases. Case names do not
need to be numeric. SensorFOAM recognizes a case with `constant`, `system`, or a
numeric time directory. Times are sorted numerically, so `2` comes before `10`.

```text
cases/
├── case_001/
│   ├── 0/
│   ├── 0.1/
│   ├── 0.2/
│   ├── constant/
│   └── system/
└── case_002/
    ├── 0/
    ├── 0.1/
    ├── 0.2/
    ├── constant/
    └── system/
```

Files directly in a time directory are default-region fields such as `p` and
`U`. Direct child directories are named regions, so `0.1/fluid/U` is the `U`
field in region `fluid`. Hidden entries are ignored.

## Install

```bash
python -m pip install .
```

## Basic workflow

```python
from pathlib import Path

from sensorfoam import SnapshotManager, SnapshotMatrixBuilder, read_snapshot_matrix

manager = SnapshotManager(Path("/path/to/openfoam/cases"))
training, testing = manager.create_split(
    case_fraction=0.8,
    time_fraction_per_case=0.7,
    random_seed=42,
)

builder = SnapshotMatrixBuilder(
    fields=[
        {"path": "p", "vector_mode": "components"},
        {"path": "U", "vector_mode": "components"},
    ],
    storage="auto",
    memory_limit_gb=2.0,
)
result = builder.build(training, name="training")

first_snapshot = read_snapshot_matrix(result, columns=0)
```

Pass `training_snapshot_ids=["case_001/0.1", ...]` to `create_split` when you
want an explicit training set. Otherwise, it uses a local seeded random generator
to select cases first and then times within each selected case. Training and
testing lists always retain the manager's deterministic order.

## Fields and matrix layout

Every result has this orientation:

```text
matrix.shape = (total degrees of freedom, number of snapshots)
```

Requested fields are stacked vertically. A scalar field adds one row per cell. A
vector field can use `vector_mode="magnitude"` to add one Euclidean magnitude
per cell, or the default `vector_mode="components"` to preserve all information.
Component ordering is exactly:

```text
[Ux for all cells, Uy for all cells, Uz for all cells]
```

`result["field_layout"]` records each field's half-open `start` and `stop` rows,
so a field can be recovered with `slice(start, stop)`. The matching
`result["volume_weights"]` has one cell-volume value per matrix row. Volumes are
repeated three times for vector components because every cell has an x, y, and z
row.

## Memory and HDF5 storage

`storage="memory"` always creates a NumPy array. `storage="hdf5"` writes the
same `/data` matrix to `output_directory/name.h5`, one column at a time.
`storage="auto"` is the default: it estimates the matrix plus two snapshot
vectors and chooses NumPy when that estimate is no larger than
`memory_limit_gb * 1024**3`; otherwise it selects HDF5. The default limit is
2.0 GiB. It is a configurable safety threshold, not a measurement of available
RAM.

HDF5 is useful for large datasets because it keeps the complete matrix on disk.
Use `read_snapshot_matrix(result, ...)` to safely load only the needed slice.

## Mesh requirements and limitations

For every selected region, SensorFOAM reads `Cx`, `Cy`, `Cz`, and `V` from the
first supplied snapshot's original case at `mesh_time="0"` by default. The cell
centres and volumes must be finite, and every volume must be positive. Selected
snapshots are assumed to have meshes compatible with this reference mesh.

This current phase supports scalar fields and three-component vector fields.
It does not include POD, GEIM, sensor placement, surrogate models, plotting,
tests, or command-line tools.

## GEIM

SensorFOAM includes GEIMTrainer for offline basis/sensor selection and
GEIMReconstructor for online reconstruction. They accept the existing snapshot
result dictionaries, support memory and HDF5 matrices, and store trained models
in HDF5. See [GEIM theory](docs/geim/README.md), the
[paper workflow](examples/paper_geim_workflow.py), the
[generalized workflow](examples/generalized_geim_workflow.py), and
[test notes](tests/README.md).
