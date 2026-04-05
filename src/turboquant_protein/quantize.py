"""
TurboQuant MSE-optimal quantization.
Implements Algorithm 1 from Section 3.1 of the paper.

Adapted from turboquant-model by Google Research.
"""

import numpy as np
from .codebook import get_codebook
from .rotation import hadamard_rotate, hadamard_rotate_inverse, generate_rotation_qr


class TurboQuantizer:
    """
    TurboQuant MSE-optimal vector quantizer (Algorithm 1).

    Global parameters (precomputed once):
    - rotation matrix Π (or Hadamard seed)
    - Lloyd-Max codebook for N(0,1)
    """

    def __init__(self, dimension: int, bit_width: int, seed: int = 42, rotation: str = "hadamard"):
        """
        Args:
            dimension: vector dimension d
            bit_width: bits per coordinate b
            seed: random seed
            rotation: "hadamard" (fast, power-of-2) or "qr" (general)
        """
        self.dimension = dimension
        self.bit_width = bit_width
        self.seed = seed
        self.rotation = rotation

        # Check if dimension is power of 2 for Hadamard
        if rotation == "hadamard":
            is_pow2 = (dimension & (dimension - 1)) == 0
            if not is_pow2:
                print(f"Warning: d={dimension} not power of 2, falling back to QR")
                self.rotation = "qr"

        # Generate rotation matrix (only for QR)
        if self.rotation == "qr":
            self.rotation_matrix = generate_rotation_qr(dimension, seed=seed)
        else:
            self.rotation_matrix = None  # Hadamard uses seed directly

        # Get Lloyd-Max codebook for N(0,1)
        self.centroids, self.boundaries = get_codebook(bit_width)

        print(f"TurboQuantizer: d={dimension}, b={bit_width}, "
              f"rotation={rotation}, codebook_size={len(self.centroids)}")

    def quantize(self, vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Quantize vectors to b-bit indices.

        Paper Algorithm 1: QUANT_mse(x)

        Args:
            vectors: (N, d) float32 array

        Returns:
            indices: (N, d) uint8 array with values in [0, 2^b)
            norms: (N,) float32 array with L2 norms
        """
        N, d = vectors.shape
        assert d == self.dimension, f"Expected d={self.dimension}, got {d}"

        # Step 1: Row-normalize and store norms
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors_normalized = vectors / (norms + 1e-8)

        # Step 2: Rotate (Algorithm 1, line 5: y ← Π · x)
        if self.rotation == "hadamard":
            rotated = hadamard_rotate(vectors_normalized, seed=self.seed)
        else:
            rotated = vectors_normalized @ self.rotation_matrix.T

        # Step 3: Scale to N(0,1) from N(0, 1/d)
        # After rotation, coordinates are ~N(0, 1/d), so multiply by sqrt(d)
        rotated_scaled = rotated * np.sqrt(d)

        # Step 4: Quantize each coordinate (Algorithm 1, line 6)
        # idx_j ← argmin_k |y_j - c_k|
        indices = np.zeros((N, d), dtype=np.uint8)

        # Vectorized searchsorted for all coordinates
        flat = rotated_scaled.reshape(-1)
        idx_flat = np.searchsorted(self.boundaries, flat)
        idx_flat = np.clip(idx_flat, 0, len(self.centroids) - 1)
        indices = idx_flat.reshape(N, d).astype(np.uint8)

        return indices, norms.squeeze()

    def dequantize(self, indices: np.ndarray, norms: np.ndarray) -> np.ndarray:
        """
        Dequantize indices back to vectors.

        Paper Algorithm 1: DEQUANT_mse(idx)

        Args:
            indices: (N, d) uint8 array
            norms: (N,) float32 array

        Returns:
            vectors: (N, d) float32 array
        """
        N, d = indices.shape
        assert d == self.dimension

        # Step 1: Lookup centroids (Algorithm 1, line 9: ỹ_j ← c_idx_j)
        reconstructed_scaled = self.centroids[indices]  # (N, d)

        # Step 2: Scale back from N(0,1) to N(0, 1/d)
        reconstructed_rotated = reconstructed_scaled / np.sqrt(d)

        # Step 3: Inverse rotate (Algorithm 1, line 10: x̃ ← Π^T · ỹ)
        if self.rotation == "hadamard":
            reconstructed = hadamard_rotate_inverse(reconstructed_rotated, seed=self.seed)
        else:
            reconstructed = reconstructed_rotated @ self.rotation_matrix

        # Step 4: Rescale by norms
        reconstructed = reconstructed * norms[:, np.newaxis]

        return reconstructed.astype(np.float32)


def compute_mse(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """Compute mean squared error"""
    return float(np.mean((original - reconstructed) ** 2))


def compute_theoretical_mse_bound(bit_width: int) -> float:
    """
    Theoretical MSE upper bound from Theorem 1.

    For unit-norm vectors:
    MSE ≤ √(3π)/2 · 1/4^b

    Args:
        bit_width: b bits per coordinate

    Returns:
        upper_bound: theoretical MSE bound
    """
    return np.sqrt(3 * np.pi) / 2 * (1 / 4**bit_width)
