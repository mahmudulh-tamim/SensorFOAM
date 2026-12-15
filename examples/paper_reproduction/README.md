# Reproduce the multi-field GEIM results

The [notebook](paper_results.ipynb) reconstructs a 17-field state from sparse
measurements of pressure, temperature and two neutron flux groups. It starts
from saved OpenFOAM fields, so you can run the analysis without a CFD solver.

**Article** · M. H. Tamim, F. A. B. Silva, R. Krpan, C. Fiorina and J. C. Ragusa.
[A generalized empirical interpolation method for direct multi-physics state reconstruction](https://doi.org/10.1016/j.apm.2026.117126).
*Applied Mathematical Modelling* **161** (2027), 117126.

**Dataset** · [Transient GeN-Foam simulations of a two-dimensional molten salt fast reactor at ten pump forcing levels](https://doi.org/10.5281/zenodo.21896632).
Zenodo, version 1.0.0. The full archive is about 315 MB and expands to about
1.6 GB. Allow additional disk space for the Python environment, models and plots.

## 1. Install the paper environment

Use Git and Python 3.10 or newer. The commands below use a POSIX shell.
If you already have the repository, start at its root and skip the first two lines.

```bash
git clone https://github.com/mahmudulh-tamim/SensorFOAM.git
cd SensorFOAM
python -m venv .venv
source .venv/bin/activate
python -m pip install -r examples/paper_reproduction/requirements.txt
```

**Temporary FluidFoam dependency.** The paper requirements install SensorFOAM
with the `examples` dependencies and the
[`feature/meshvisu-boundary-projection` branch of the FluidFoam fork](https://github.com/mahmudulh-tamim/fluidfoam/tree/feature/meshvisu-boundary-projection).
The plotter needs `MeshVisu(region=...)` for the two regional wedge meshes.
The branch can change. To repeat the tested run after it moves, replace the
branch name after the final `@` in [`examples/requirements.txt`](../requirements.txt) with the tested commit
[`327b072ec6eabff0dc1fb3cdb021bd73d33bd337`](https://github.com/mahmudulh-tamim/fluidfoam/commit/327b072ec6eabff0dc1fb3cdb021bd73d33bd337)
and install in a new environment. The core package keeps its standard
FluidFoam dependency.

## 2. Prepare the full dataset once

Choose **one** of the following commands from the repository root.
The public download requires the Zenodo record to be published.

```bash
# Download from Zenodo
python test_data/download_example_data.py

# Or use a copy of the full archive, including during prepublication review
python test_data/download_example_data.py --archive /path/to/case_space.tar.xz
```

The script checks SHA-256 before extracting, then installs `case_space/` and
`LICENSES/` under `test_data/msfr/`. It leaves existing directories alone.
The sample ZIP only contains one case and cannot supply the training and test sets.

To use another location, add `--destination /path/to/msfr` with a new directory.
For that layout or an already extracted copy, set the path to the directory
containing cases `1` through `10` before starting Jupyter.

```bash
export SENSORFOAM_CASE_SPACE=/path/to/msfr/case_space
```

## 3. Run and check the results

```bash
jupyter lab examples/paper_reproduction/paper_results.ipynb
```

Select the Python kernel from the environment above, then choose **Restart
Kernel and Run All Cells**. Start from the top each time. The notebook uses
the same fitted model for all ranks and retains the reconstructions in memory.

| Check | Expected result |
|---|---|
| Training cases | 1, 3, 4, 5, 6, 8, 9 at 1–20 s, giving 140 columns |
| Test cases | 2, 7, 10 at 1–20 s, giving 60 columns |
| Matrix rows | 17 fields × 8,595 cells = 146,115, using velocity magnitude |
| Figure 2(a) | At rank 16, 11 temperature, 2 pressure, 1 fast flux and 2 thermal flux sensors |
| Figures 3(a) and 4 | Field-wise reconstruction errors and comparison with projection at ranks 4, 8, …, 64 |
| Figure 5 | Case `2/7`, rank 16, ten noise levels and 512 realizations per level |
| Table 1 and Figures 6–7 | Zone, boundary, mixed and unconstrained placements evaluated on the same 60 snapshots |

For a numerical check, the rank-16 mean global relative interpolation and
projection errors in the reference run were `2.201947e-4` and `1.255951e-4`.
These are means across the test set. Figure 4 displays medians and percentile
bands. For Figure 5, compare the theoretical log intercepts with the printed
values to three decimal places. The empirical estimates use a fixed seed.

The notebook also includes POD and noise-amplification diagnostics.
It covers the normalized MF-GEIM study. The UMF-GEIM comparison panels in
Figures 2(b) and 3(b) are outside its scope.

The results go to `.local/outputs/paper_reproduction/` in the checkout.
Find the unconstrained HDF5 model in `geim/`, three constrained models in
`masked_experiments/`, and figures in `plots/`. The two `sensor_fields_table`
files list the selected fields in order. Save any results you want to keep
before rerunning. Generated data and outputs are ignored by Git.

### Interpreting the conditioning warnings

The four rank-64 fits trigger a sensitivity warning. For the unconstrained
model, the reference run gave the following means across the 60 held-out
snapshots. The condition number refers to the normalized interpolation
system at the listed rank.

| Rank | Interpolation error | Projection error | Condition number |
|---|---:|---:|---:|
| 16 | 2.201947e-4 | 1.255951e-4 | 2.196e5 |
| 36 | 1.264049e-4 | 5.018074e-5 | 3.093e6 |
| 64 | 4.033899e-4 | 3.220477e-5 | 7.104e8 |

Rank 36 had the lowest mean interpolation error among the 16 ranks tested
in this run. The projection error continued to fall as the basis grew.
The interpolation system became more sensitive to perturbations. This
comparison alone cannot establish the cause of the error increase. To
select a rank for a new predictive study, tune it on a separate validation
set and reserve the test set for final evaluation.

The projection uses a volume-weighted QR reduction followed by a
column-scaled least-squares solve. See the [method guide](../../src/sensorfoam/README.md)
for the error comparison and the warning threshold.
