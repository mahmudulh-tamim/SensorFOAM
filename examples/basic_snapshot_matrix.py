"""A beginner-friendly SensorFOAM workflow.

Change ``source_directory`` and the field paths before running this script on
your own OpenFOAM cases. Importing this module does nothing; the workflow runs
only when the file is executed directly.
"""

from pathlib import Path
import logging

from sensorfoam import SnapshotManager, SnapshotMatrixBuilder, read_snapshot_matrix


def main() -> None:
    """Discover snapshots, build training data, and inspect one field slice."""
    # Show SensorFOAM's useful progress messages without changing library logging.
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    # Replace this placeholder with the directory that contains your case folders.
    source_directory = Path("/replace/with/your/openfoam/cases")

    # The manager reads only directory names; it never modifies OpenFOAM cases.
    manager = SnapshotManager(source_directory)
    print("Discovered cases:", manager.case_names)
    print("Discovered snapshots:", [snapshot["snapshot_id"] for snapshot in manager.snapshots])
    print("Available fields:", manager.available_fields)

    # A fixed seed makes the same case/time selection reproducible.
    training_snapshots, testing_snapshots = manager.create_split(
        case_fraction=0.8,
        time_fraction_per_case=0.7,
        random_seed=42,
    )
    print("Training snapshots:", [snapshot["snapshot_id"] for snapshot in training_snapshots])
    print("Testing snapshots:", [snapshot["snapshot_id"] for snapshot in testing_snapshots])

    # Each dictionary names one field. Components preserve Ux, Uy, and Uz.
    builder = SnapshotMatrixBuilder(
        fields=[
            {"path": "p", "vector_mode": "components"},
            {"path": "U", "vector_mode": "components"},
        ],
        storage="auto",
        memory_limit_gb=2.0,
        output_directory="snapshot_matrices",
    )
    result = builder.build(training_snapshots, name="training")
    print("Storage:", result["storage"])
    print("Matrix shape:", result["shape"])
    print("Volume-weight shape:", result["volume_weights"].shape)

    # This works for both NumPy and HDF5 results. It reads one matrix column.
    first_snapshot_column = read_snapshot_matrix(result, columns=0)
    print("First snapshot column shape:", first_snapshot_column.shape)

    # The layout dictionary tells us which rows belong to pressure p.
    pressure_layout = result["field_layout"]["p"]
    pressure_rows = slice(pressure_layout["start"], pressure_layout["stop"])
    first_pressure_field = read_snapshot_matrix(result, rows=pressure_rows, columns=0)
    print("First pressure field shape:", first_pressure_field.shape)


if __name__ == "__main__":
    main()
