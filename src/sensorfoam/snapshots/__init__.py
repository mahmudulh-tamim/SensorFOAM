"""OpenFOAM snapshot discovery and snapshot-matrix construction utilities."""

from .snapshot_manager import SnapshotManager
from .snapshot_matrix_builder import (
    SnapshotMatrixBuilder,
    read_snapshot_matrix,
)

__all__ = [
    "SnapshotManager",
    "SnapshotMatrixBuilder",
    "read_snapshot_matrix",
]
