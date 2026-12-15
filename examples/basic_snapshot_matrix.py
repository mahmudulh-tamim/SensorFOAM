"""Run with python examples/basic_snapshot_matrix.py from the checkout."""

from tempfile import TemporaryDirectory

from channel import make_channel, split
from sensorfoam import SnapshotManager, SnapshotMatrixBuilder, read_snapshot_matrix


def main():
    with TemporaryDirectory() as work:
        manager = SnapshotManager(make_channel(work))
        training, testing = split(manager)
        print(f"Training snapshots: {len(training)}, test snapshots: {len(testing)}")

        builder = SnapshotMatrixBuilder(
            fields=[{"path": "T"}, {"path": "U", "vector_mode": "magnitude"}]
        )
        train = builder.build(training, name="train")
        print("Matrix shape:", train["shape"])

        block = train["field_layout"]["T"]
        rows = slice(block["start"], block["stop"])
        temperature = read_snapshot_matrix(train, rows=rows, columns=0)
        print(f'Peak temperature in {train["snapshot_ids"][0]}: {temperature.max():.2f} K')


if __name__ == "__main__":
    main()
