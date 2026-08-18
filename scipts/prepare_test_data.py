"""Prepare the external SensorFOAM test dataset.

This script extracts the locally supplied ``case_space.tar`` archive into the
repository's ``test_data`` directory.

Expected input
--------------
test_data/archives/case_space.tar

Expected output
---------------
test_data/case_space/

The archive and extracted dataset are external test data and should not be
committed to Git.
"""

from pathlib import Path
import tarfile


# ---------------------------------------------------------------------------
# Repository paths
# ---------------------------------------------------------------------------

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]

TEST_DATA_DIRECTORY = REPOSITORY_ROOT / "test_data"

ARCHIVE_PATH = (
    TEST_DATA_DIRECTORY
    / "archives"
    / "case_space.tar"
)

EXPECTED_DATASET_PATH = (
    TEST_DATA_DIRECTORY
    / "case_space"
)


# ---------------------------------------------------------------------------
# Validate the archive
# ---------------------------------------------------------------------------

if not ARCHIVE_PATH.exists():
    raise FileNotFoundError(
        "The case_space archive was not found.\n\n"
        f"Expected location:\n    {ARCHIVE_PATH}\n\n"
        "Place case_space.tar there and run this script again."
    )


if not tarfile.is_tarfile(ARCHIVE_PATH):
    raise ValueError(
        f"{ARCHIVE_PATH} is not a valid TAR archive."
    )


# ---------------------------------------------------------------------------
# Avoid accidentally extracting the dataset repeatedly
# ---------------------------------------------------------------------------

if EXPECTED_DATASET_PATH.exists():
    raise FileExistsError(
        "The case_space dataset already exists.\n\n"
        f"Existing directory:\n    {EXPECTED_DATASET_PATH}\n\n"
        "Remove it manually if you intentionally want to extract "
        "the archive again."
    )


# ---------------------------------------------------------------------------
# Extract
# ---------------------------------------------------------------------------

print(f"Archive: {ARCHIVE_PATH}")
print(f"Extracting into: {TEST_DATA_DIRECTORY}")


with tarfile.open(
    ARCHIVE_PATH,
    mode="r:*",
) as archive:

    archive.extractall(
        path=TEST_DATA_DIRECTORY,
        filter="data",
    )


# ---------------------------------------------------------------------------
# Verify the expected result
# ---------------------------------------------------------------------------

if not EXPECTED_DATASET_PATH.is_dir():
    raise RuntimeError(
        "The archive was extracted successfully, but the expected "
        "case_space directory was not created.\n\n"
        "Inspect the archive's top-level directory structure."
    )


print()
print("Test dataset is ready:")
print(EXPECTED_DATASET_PATH)