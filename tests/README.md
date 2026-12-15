# Testing SensorFOAM

Run the commands below from the repository root. Use the same virtual
environment as the [introductory notebooks](../examples/README.md).

## Everyday checks

If you already installed the examples, skip the first command.

```bash
python -m pip install -r examples/requirements.txt
python -m pip install -e ".[test]"
python -m pytest -q
```

After installation these tests run offline without OpenFOAM or the paper
dataset. Pytest creates temporary directories for case files, HDF5 matrices
and trained models. The tests marked `integration` are deselected by default.

To follow one calculation, start with the two basis vectors in
[test_geim.py](test_geim.py). Run just that example with

```bash
python -m pytest -q tests/test_geim.py -k paper_era
```

| Question | Where to look |
|---|---|
| Which cases, times and fields become matrix columns and rows? | [Snapshots](test_snapshots.py) |
| How do field and region masks restrict placement? | [Masks](test_masks.py) |
| Are POD modes orthonormal under volume weighting? | [POD](test_pod.py) |
| Do field errors and weighted projections match hand calculations and a dense solve? | [Error analysis](test_error_analysis.py) |
| How do conditioning, rank and measurement perturbations affect a solve? | [Numerical checks](test_numerics.py) |
| How do the four sensor types measure a field? | [Sensors](test_sensors.py) |
| Which measurements are selected and reproduced? | [GEIM](test_geim.py) and [DGEIM](test_dgeim.py) |
| How does measurement noise affect the reconstruction? | [Noise](test_noise.py) |
| Do NumPy and HDF5 give the same results? | [Storage](test_storage.py) |

The small numerical examples use [scalar_snapshots](samples.py) to give
each field a line of cells with known volumes. The file-reading tests use
[the channel from the lessons](../examples/channel.py).

## Check the paper results

Prepare the full archive following the [paper setup guide](../examples/paper_reproduction/README.md).
The default location is `test_data/msfr/case_space`. For an existing copy
elsewhere, set `SENSORFOAM_CASE_SPACE` to the directory containing cases
`1` through `10`. Then run

```bash
python -m pytest -q -m integration
```

The [paper tests](integration/test_paper.py) verify that both regional wedge
meshes project to 17,423 edges and 8,828 vertices in the yz plane. They
read 140 training and 60 test snapshots and fit one rank-16 model.
They check the ordered sensor fields,
the mean volume-weighted relative interpolation error at ranks 4 and 16,
the rank-16 projection error, and the theoretical log intercepts in Figure 5. The error tolerance reflects
the recorded reference precision. The intercepts allow half a unit in the
last reported decimal place.

These checks never download data. An explicit integration run fails if the
case directory is missing. They cover selected numerical results. Use the
paper notebook to run all ranks, constrained placements and plots.
