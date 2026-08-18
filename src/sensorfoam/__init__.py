"""SensorFOAM's small public API.

SensorFOAM currently helps researchers turn OpenFOAM time directories into a
matrix.  Import the two main classes to discover data and build a matrix:

    from sensorfoam import SnapshotManager, SnapshotMatrixBuilder

``read_snapshot_matrix`` reads a slice from either a NumPy or HDF5 result
dictionary.  The package never modifies the original OpenFOAM case files.
"""

from .geim import GEIMReconstructor, GEIMTrainer
from .snapshots.snapshot_manager import SnapshotManager
from .snapshots.snapshot_matrix_builder import SnapshotMatrixBuilder, read_snapshot_matrix

__all__ = ["GEIMReconstructor", "GEIMTrainer", "SnapshotManager", "SnapshotMatrixBuilder", "read_snapshot_matrix"]
