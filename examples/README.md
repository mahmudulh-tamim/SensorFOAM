# Learn SensorFOAM

Can four thermometers recover the temperature and speed throughout a channel?
These nine short lessons explore that question. Each notebook runs independently
and ends with an experiment you can try.

## Start here

From the SensorFOAM repository root, use Git and Python 3.10 or newer.
The following commands use a POSIX shell. The lessons and the paper share
one environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r examples/requirements.txt
jupyter lab examples/01_snapshot_management.ipynb
```

The requirements pin the [upstream FluidFoam merge](https://github.com/fluiddyn/fluidfoam/pull/85)
that adds wedge projection and named mesh regions. If you installed the
previous fork, activate that environment and run the following commands once.
Both builds report version `0.4.0`, so pip may otherwise keep the older build.

```bash
python -m pip uninstall -y fluidfoam
python -m pip install -r examples/requirements.txt
```

Select the Python kernel from this environment and choose **Run All Cells**.
Keep [channel.py](channel.py) beside the notebooks. Jupyter normally starts
the kernel in the notebook directory. If your editor starts at the repository
root, run `%cd examples` in a cell first.

For a first calculation without Jupyter, run
`python examples/basic_snapshot_matrix.py` from the repository root.

## Choose a question

| Lesson | Question | Main API |
|---|---|---|
| [01 · Snapshots](01_snapshot_management.ipynb) | How do I hold out a whole case? | `SnapshotManager` |
| [02 · Matrices](02_snapshot_matrix.ipynb) | How do I read one field from memory or HDF5? | `SnapshotMatrixBuilder`, `read_snapshot_matrix` |
| [03 · POD](03_pod.ipynb) | How many modes capture 95% of the training energy? | `PODCalculator` |
| [04 · GEIM](04_geim.ipynb) | What can I reconstruct with four temperature readings? | `GEIMTrainer`, `GEIMReconstructor`, `GEIMErrorAnalysis` |
| [05 · DGEIM](05_dgeim.ipynb) | How do measured rows determine POD coefficients? | `DGEIM` |
| [06 · Placement constraints](06_sensor_constraints.ipynb) | What happens when sensors can only go upstream? | `SnapshotMatrixBuilder.mask_fields` |
| [07 · Measurement noise](07_noise_sensitivity.ipynb) | When does sensor noise dominate interpolation error? | `NoiseSensitivityAnalyzer` |
| [08 · Visualization](08_visualization.ipynb) | Where is the reconstruction least accurate? | `GEIMDGEIMVisualizer2D` |
| [09 · Sensor types](09_sensors.ipynb) | How do spatial averages change a reading and its reconstruction? | `Sensor`, `GEIMTrainer`, `DGEIM` |

## One experiment, three speeds

[The channel helper](channel.py) writes small synthetic fields in OpenFOAM
format to a temporary workspace. Each of three cases contains six time steps
on the same 32 × 12 grid. The mesh files support reading and plotting only.
You can run every lesson without OpenFOAM or a Zenodo download.

- **Train** on the slow and fast cases (12 snapshots).
- **Test** on the medium case (6 snapshots).
- **Compare** temperature in kelvin and velocity magnitude in metres per
  second separately. The grid has equal cell volumes, so `field_rmse` takes
  a simple root mean square over all cells and test times.

Lessons 1 and 2 show the complete input workflow. Later lessons reuse it
through `split` and `matrices` in `channel.py`. The model calls stay visible
in each notebook. To use your own data, replace the synthetic case path,
select your own case names and specify the fields present in your snapshots.
See the [expected directory layout](../README.md#expected-case-layout).

## Continue with the paper

The [paper workflow](paper_reproduction/README.md) uses real multi-region
cases, a separate dataset and the same Python environment.
