"""Scientific analysis and post-processing for SensorFOAM algorithms."""

from .error_analysis import BasisErrorAnalysis, ErrorAnalysis, GEIMErrorAnalysis
from .noise_sensitivity import (
    GaussianNoiseCase,
    NoiseSensitivityAnalyzer,
    NoiseSensitivityResult,
)

__all__ = [
    "GaussianNoiseCase",
    "ErrorAnalysis",
    "BasisErrorAnalysis",
    "GEIMErrorAnalysis",
    "NoiseSensitivityAnalyzer",
    "NoiseSensitivityResult",
]
