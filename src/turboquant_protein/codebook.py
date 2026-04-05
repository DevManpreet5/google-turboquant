"""
Lloyd-Max optimal codebook for N(0,1) distribution.
Adapted from turboquant-model by Google Research.
"""

import numpy as np
from scipy.stats import norm


def compute_lloyd_max_gaussian(n_levels: int, n_iters: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute optimal Lloyd-Max codebook for N(0,1) distribution.

    After random rotation, coordinates follow approximately N(0, 1/d).
    We scale this to N(0,1) for standard codebook.

    Paper reference: Section 3.1
    "For high dimensions d, the distribution converges to N(0, 1/d)"

    Returns:
        centroids: (n_levels,) sorted codebook centroids
        boundaries: (n_levels+1,) quantization boundaries
    """
    sigma = 1.0
    boundaries = np.linspace(-3.5 * sigma, 3.5 * sigma, n_levels + 1)
    boundaries[0] = -1e10
    boundaries[-1] = 1e10
    centroids = np.zeros(n_levels)

    # Lloyd-Max iterations
    for _ in range(n_iters):
        # Update centroids: E[X | X in bin_i]
        for i in range(n_levels):
            lo, hi = boundaries[i], boundaries[i + 1]
            p = norm.cdf(hi) - norm.cdf(lo)
            if p > 1e-15:
                # Conditional expectation for truncated normal
                centroids[i] = (norm.pdf(lo) - norm.pdf(hi)) / p
            else:
                centroids[i] = (max(lo, -3.5) + min(hi, 3.5)) / 2

        # Update boundaries: midpoints
        for i in range(1, n_levels):
            boundaries[i] = (centroids[i - 1] + centroids[i]) / 2

    return centroids.astype(np.float32), boundaries.astype(np.float32)


def get_codebook(bit_width: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Get Lloyd-Max codebook for given bit-width.

    Args:
        bit_width: bits per coordinate (1,2,3,4,...)

    Returns:
        centroids: (2^bit_width,) centroids for N(0,1)
        boundaries: (2^bit_width-1,) inner boundaries
    """
    n_levels = 2 ** bit_width
    centroids, boundaries = compute_lloyd_max_gaussian(n_levels)
    return centroids, boundaries[1:-1]  # exclude -inf, +inf
