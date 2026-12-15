# External data

For the [paper notebook](../examples/paper_reproduction/README.md), run
`python test_data/download_example_data.py` from the repository root. To use
a local copy, append `--archive /path/to/case_space.tar.xz`. This creates
`msfr/case_space/` and `msfr/LICENSES/` here. The program verifies the full
archive and leaves an existing destination untouched.

For older experiments, `python test_data/prepare_legacy_data.py` extracts
`test_data/archives/case_space.tar` into `test_data/case_space/`.
The paper workflow does not read or overwrite those paths. Keep datasets
and extracted cases out of Git.
