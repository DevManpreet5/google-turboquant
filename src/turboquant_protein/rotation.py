"""
Random rotation for TurboQuant.
Adapted from turboquant-model by Google Research.

Two methods:
- "qr": Haar-distributed via QR decomposition
- "hadamard": Fast Walsh-Hadamard + random signs (O(d log d))
"""

import numpy as np
import math


def generate_rotation_qr(d: int, seed: int = 42) -> np.ndarray:
    """
    Generate Haar-distributed random orthogonal matrix via QR.

    Paper reference: Algorithm 1, line 2
    "Generate a random rotation matrix Π ∈ R^(d×d)"

    Args:
        d: dimension
        seed: random seed

    Returns:
        Q: orthogonal (d,d) matrix
    """
    rng = np.random.RandomState(seed)
    G = rng.randn(d, d)
    Q, R = np.linalg.qr(G)

    # Fix sign ambiguity for proper Haar distribution
    diag_sign = np.sign(np.diag(R))
    Q = Q * diag_sign[np.newaxis, :]

    return Q.astype(np.float32)


def fwht(x: np.ndarray) -> np.ndarray:
    """
    Fast Walsh-Hadamard Transform (unnormalized).

    Args:
        x: (N, d) array where d is power of 2

    Returns:
        transformed (N, d) array
    """
    N, d = x.shape
    h = 1
    result = x.copy()

    while h < d:
        for i in range(0, d, h * 2):
            for j in range(i, i + h):
                a = result[:, j]
                b = result[:, j + h]
                result[:, j] = a + b
                result[:, j + h] = a - b
        h *= 2

    return result


def hadamard_rotate(X: np.ndarray, seed: int) -> np.ndarray:
    """
    Forward Hadamard rotation: X @ Pi^T where Pi = H D / sqrt(d).

    Much faster than QR for power-of-2 dimensions: O(d log d) vs O(d²).

    Args:
        X: (N, d) array, d must be power of 2
        seed: random seed for sign vector

    Returns:
        rotated (N, d) array
    """
    N, d = X.shape
    assert d & (d - 1) == 0, f"d must be power of 2, got {d}"

    # Generate random ±1 signs
    rng = np.random.RandomState(seed)
    signs = rng.choice([-1, 1], size=d).astype(np.float32)

    # Apply: sign-flip → FWHT → normalize
    return fwht(X * signs) / np.sqrt(d)


def hadamard_rotate_inverse(Y: np.ndarray, seed: int) -> np.ndarray:
    """
    Inverse Hadamard rotation: Y @ Pi.

    Args:
        Y: (N, d) array
        seed: same seed as forward

    Returns:
        (N, d) array
    """
    N, d = Y.shape

    # Same signs as forward
    rng = np.random.RandomState(seed)
    signs = rng.choice([-1, 1], size=d).astype(np.float32)

    # Apply: FWHT → normalize → sign-flip
    return fwht(Y) / np.sqrt(d) * signs
