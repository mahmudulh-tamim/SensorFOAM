# Contributing to SensorFOAM

## Run a small calculation first

Follow the [example setup](examples/README.md) from a fresh virtual
environment. Start with the channel in lesson 1. For a change to a sensor,
run [lesson 9](examples/09_sensors.ipynb) and compare its readings before
and after the change.

From the repository root with that environment active, run

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

See the [testing guide](tests/README.md) for the separate paper checks.
A routine contribution can run entirely on synthetic data.

## Change one behavior at a time

1. Describe the expected numerical behavior. Show a small input and a
   hand calculation, independent solver or other reference result.
2. Add a regression test that would fail under the previous behavior.
   For a bug fix, include the smallest case that reproduces it.
3. Keep sensor physics in `sensors.py`, selection and solves in the
   method modules, and plotting in `visualization/`. Keep data preparation
   in `test_data/`.
4. Document any new units, array shapes and assumptions in the
   [method guide](src/sensorfoam/README.md). Update relevant notebooks and
   run their cells in order from a fresh kernel.

Use a temporary directory for output. Keep case files, generated HDF5
models, notebook outputs, credentials and private links out of commits.

## Review a numerical change

Check field order, sample order, volume weights, masks and the training
split before comparing results. Report the norm, rank and tolerance.
Sign changes in individual POD modes can leave an equivalent subspace.
Compare weighted projections when singular values are repeated.

For a pull request, summarize the behavior change, test commands, results
and known limitations. Explain any changed scientific reference values.
If an input format or saved model changes, describe compatibility and how
to migrate existing files.

## Check a release locally

Build from a clean checkout with Python 3.10 or newer.

```bash
python -m pip install build twine
python -m build
python -m twine check --strict dist/*
```

Install the wheel in a fresh environment and run the tests from outside
the checkout. Verify that imports resolve to the installed package.
Check that the version in `pyproject.toml`, `CITATION.cff` and the change
log agrees. Review both archives for accidental data or local paths.
