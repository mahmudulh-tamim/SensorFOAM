# SensorFOAM changes

## 0.1.0 · First release candidate

- Discover OpenFOAM cases, split snapshots and assemble NumPy or HDF5 matrices.
- Compute volume-weighted POD modes and train GEIM and DGEIM models.
- Share point, speed, volume-average and Gaussian readings across the methods.
- Report interpolation conditioning at every rank and check numerical rank
  before using POD directions for DGEIM.
- Analyze noise in normalized GEIM readings and plot fields on planar meshes.
- Include nine introductory notebooks and a separate workflow for the paper.
- Prepare data with `test_data/download_example_data.py`. Paper outputs go
  to `.local/outputs/paper_reproduction/`.

Use [the method guide](src/sensorfoam/README.md) for assumptions and limits.
This version evaluates sensors on snapshot matrices. Direct input of
independent measurement streams is deferred.
