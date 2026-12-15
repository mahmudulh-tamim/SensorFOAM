"""Read snapshots, build reduced models and evaluate reconstructions.

Plotting tools live in sensorfoam.visualization so importing the numerical
API does not require a plotting environment.
"""

from .analysis import BasisErrorAnalysis, ErrorAnalysis, GEIMErrorAnalysis, NoiseSensitivityAnalyzer
from .decomposition import PODCalculator
from .dgeim import DGEIM
from .geim import GEIMReconstructor, GEIMTrainer
from .sensors import Sensor
from .snapshots import SnapshotManager, SnapshotMatrixBuilder, read_snapshot_matrix

__all__ = [
    "SnapshotManager",
    "SnapshotMatrixBuilder",
    "read_snapshot_matrix",
    "PODCalculator",
    "Sensor",
    "GEIMTrainer",
    "GEIMReconstructor",
    "DGEIM",
    "ErrorAnalysis",
    "BasisErrorAnalysis",
    "GEIMErrorAnalysis",
    "NoiseSensitivityAnalyzer",
]
