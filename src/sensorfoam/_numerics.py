"""Small numerical checks shared by the two interpolation methods."""

import warnings

import numpy as np


def check_interpolation(matrix: np.ndarray) -> np.ndarray:
    """Check every usable leading system and return its 2-norm condition number.

    A full model can be well conditioned even when a smaller rank is singular.
    The warning threshold is a rule of thumb for losing half the available
    digits in the worst case. It does not estimate the reconstruction error.
    """
    if not np.isfinite(matrix).all():
        raise ValueError("Interpolation matrix contains nonfinite values.")
    eps = np.finfo(matrix.dtype).eps
    conditions = np.empty(len(matrix))
    for rank in range(1, len(matrix) + 1):
        singular = np.linalg.svd(matrix[:rank, :rank], compute_uv=False)
        if singular[-1] <= rank * eps * singular[0]:
            raise ValueError(f"Numerically singular interpolation matrix at rank {rank}.")
        conditions[rank - 1] = singular[0] / singular[-1]

    worst = int(np.argmax(conditions))
    if conditions[worst] > 1 / np.sqrt(eps):
        warnings.warn(
            f"Ill-conditioned interpolation at rank {worst + 1} "
            f"(condition number {conditions[worst]:.3g}). "
            "Compare lower ranks on held-out snapshots and assess noise sensitivity.",
            RuntimeWarning,
            stacklevel=3,
        )
    return conditions
