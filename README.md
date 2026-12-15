# SensorFOAM: Sensor Selection and Data Assimilation in OpenFOAM

SensorFOAM turns OpenFOAM snapshots into matrices, learns reduced models and
reconstructs fields from sparse measurements. It reads the original cases
without modifying them.

The [method and API guide](src/sensorfoam/README.md) explains the mathematics,
measurement conventions, numerical checks and return values.

## Learn with a small example

Start with the [nine short lessons](examples/README.md). They generate a
small channel in a temporary directory, so you can explore the full workflow
without downloading a dataset. From the repository root or an extracted source archive, run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r examples/requirements.txt
jupyter lab examples/01_snapshot_management.ipynb
```

For a short review, open [lesson 4](examples/04_geim.ipynb) to see how
four observations recover two fields. Then [lesson 9](examples/09_sensors.ipynb)
shows how a sensor's footprint changes the readings and reconstruction.
Both notebooks run independently.

Use `from sensorfoam import ...` for snapshot handling, POD, GEIM, DGEIM,
error analysis and noise analysis. Plotting tools are in `sensorfoam.visualization`.

## Reproduce the paper

The [paper notebook](examples/paper_reproduction/paper_results.ipynb) uses
200 reconstructed OpenFOAM snapshots to train and evaluate multi-field GEIM.
The [setup guide](examples/paper_reproduction/README.md) covers the paper
environment, the [Zenodo data](https://doi.org/10.5281/zenodo.21896632),
offline setup and checks against [Tamim et al.](https://doi.org/10.1016/j.apm.2026.117126).
No OpenFOAM installation is needed to analyze the saved fields.

## Where to find things

| Folder | Contents |
|---|---|
| [examples/](examples/README.md) | Nine lessons and the paper notebook |
| [src/sensorfoam/](src/sensorfoam/) | Python package, including the numerical methods and visualization tools |
| [test_data/](test_data/README.md) | Dataset setup scripts and locally extracted cases |
| [tests/](tests/README.md) | Fast checks and paper regression tests |

The paper notebook saves models, tables and figures in
`.local/outputs/paper_reproduction/`. Git ignores this local workspace
and the downloaded cases.

## Run the tests

From the repository root in the example environment, run

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

The default tests generate small examples locally. See the
[testing guide](tests/README.md) to check the paper results with the full dataset.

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
`memory_limit_gb * 1024**3`. Otherwise it selects HDF5. The builder defaults
to 100 GiB. The example above sets a 2 GiB limit. Choose a threshold that
fits the available memory on your machine.

HDF5 is useful for large datasets because it keeps the complete matrix on disk.
Use `read_snapshot_matrix(result, ...)` to safely load only the needed slice.

## Mesh requirements and limitations

For every selected region, SensorFOAM reads `Cx`, `Cy`, `Cz`, and `V` from the
first supplied snapshot's original case at `mesh_time="0"` by default. The cell
centres and volumes must be finite, and every volume must be positive. Selected
snapshots are assumed to have meshes compatible with this reference mesh.

The matrix builder supports scalar fields and three-component vector fields.

## Choose a sensor

A sensor defines how to measure a field. GEIM and DGEIM select the cell
where each measurement is centered. Both methods accept the same
`sensor_definitions` dictionary.

| Definition | Reading |
|---|---|
| `{"type": "point"}` | Value at one cell, the default for scalar fields and stored speeds |
| `{"type": "vector_magnitude"}` | Speed from three components or a stored magnitude |
| `{"type": "volume_average", "radius": 0.10}` | Volume-weighted mean of cells with centers strictly inside the radius |
| `{"type": "gaussian", "sigma": 0.05}` | Volume-weighted mean with weights that decay as a Gaussian with distance |

Use the mesh length units for radius and sigma. Masks restrict which cells
can host a sensor. A spatial average still uses the surrounding field.

For the [channel example](examples/09_sensors.ipynb), first read the
temperature at one location across all snapshots. Then let the models
choose four locations with that same measurement rule.

```python
from sensorfoam import Sensor, GEIMTrainer, GEIMReconstructor, DGEIM

gaussian = {"type": "gaussian", "sigma": 0.05}
thermometer = Sensor(train, "T", gaussian)
history = thermometer.measure(train["matrix"], cells=175)

definitions = {"T": gaussian}
trainer = GEIMTrainer(4, ["T"], sensor_definitions=definitions)
fit = trainer.fit(train, "temperature.h5")
model = GEIMReconstructor(fit["model_path"])
prediction = model.reconstruct(test, rank=4)

dgeim = DGEIM(4, ["T"], sensor_definitions=definitions)
dgeim.fit(train)
pod_prediction = dgeim.reconstruct(test)
```

`Sensor.measure` returns readings in field units. `model.measure(test, rank=4)`
returns the four rows of readings divided by their GEIM training scales.
Noise analysis adds noise to these normalized readings.

For velocity, use `{"path": "U", "vector_mode": "magnitude"}` in the builder
to keep measurements linear in the stored state. DGEIM requires this for
velocity observations. GEIM can also read raw component blocks, where taking
the magnitude is nonlinear and exact interpolation is not guaranteed.

For an averaging sensor, `sensor_local_indices` and DGEIM's
`sensor_global_rows` locate its center. Check interpolation by comparing
the weighted readings as shown in [lesson 9](examples/09_sensors.ipynb).

## GEIM

SensorFOAM includes GEIMTrainer for offline basis/sensor selection and
GEIMReconstructor for online reconstruction. They accept the existing snapshot
result dictionaries, support memory and HDF5 matrices, and store trained models
in HDF5. See the [paper workflow](examples/paper_reproduction/README.md)
for a complete example with error analysis, sensor placement and noise sensitivity.

## Compare a reconstruction with the best fit in its basis

```python
from sensorfoam.analysis import GEIMErrorAnalysis

analysis = GEIMErrorAnalysis(test, fit["model_path"])
errors = analysis.reconstruction_errors(prediction)
projection = analysis.projection_errors(rank=4)
print(errors["global"]["relative_stats"]["mean"])
print(projection["global"]["relative_stats"]["mean"])
```

[Lesson 4](examples/04_geim.ipynb) runs this comparison on six snapshots.
The [analysis guide](src/sensorfoam/README.md#error-analysis) covers field
statistics, reporting masks, rank sweeps and in-memory bases.

## Cite and contribute

Use [CITATION.cff](CITATION.cff) for the software citation. For the research
method, cite [Tamim et al., Applied Mathematical Modelling](https://doi.org/10.1016/j.apm.2026.117126).
See the [change log](CHANGELOG.md), [contribution guide](CONTRIBUTING.md)
and [MIT license](LICENSE).
