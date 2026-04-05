"""
TurboQuant MSE-optimal quantization.
Implements Algorithm 1 from Section 3.1 of the paper.

Adapted from turboquant-model by Google Research.
"""

import numpy as np
from .codebook import get_codebook
from .rotation import hadamard_rotate, hadamard_rotate_inverse, generate_rotation_qr


# ---------------------------------------------------------------------------
# Bit packing / unpacking for 2-bit, 3-bit, 4-bit
# ---------------------------------------------------------------------------


def pack_2bit(indices: np.ndarray) -> np.ndarray:
    """Pack 2-bit indices (0-3) into uint8, 4 per byte.

    Args:
        indices: (..., N) array with values in [0, 3], N must be multiple of 4

    Returns:
        packed: (..., N//4) uint8 array
    """
    assert indices.shape[-1] % 4 == 0, "Last dim must be multiple of 4 for 2-bit packing"

    v0 = indices[..., 0::4].astype(np.uint8)
    v1 = indices[..., 1::4].astype(np.uint8)
    v2 = indices[..., 2::4].astype(np.uint8)
    v3 = indices[..., 3::4].astype(np.uint8)

    return v0 | (v1 << 2) | (v2 << 4) | (v3 << 6)


def unpack_2bit(packed: np.ndarray, N: int) -> np.ndarray:
    """Unpack uint8 -> 2-bit indices.

    Args:
        packed: (..., N//4) uint8 array
        N: original last dimension

    Returns:
        indices: (..., N) uint8 array
    """
    v0 = (packed & 0x03).astype(np.uint8)
    v1 = ((packed >> 2) & 0x03).astype(np.uint8)
    v2 = ((packed >> 4) & 0x03).astype(np.uint8)
    v3 = ((packed >> 6) & 0x03).astype(np.uint8)

    result = np.stack([v0, v1, v2, v3], axis=-1)
    return result.reshape(*packed.shape[:-1], N)


def pack_3bit(indices: np.ndarray) -> np.ndarray:
    """Pack 3-bit indices (0-7) into uint8 array (vectorized).

    Args:
        indices: (..., N) array with values in [0, 7]

    Returns:
        packed: (..., (N*3+7)//8) uint8 array
    """
    shape = indices.shape[:-1]
    N = indices.shape[-1]

    # Calculate output size
    total_bits = N * 3
    num_bytes = (total_bits + 7) // 8

    packed = np.zeros((*shape, num_bytes), dtype=np.uint8)

    # Process in groups of 8 values (fits into 3 bytes)
    num_complete_groups = N // 8
    remainder = N % 8

    for g in range(num_complete_groups):
        idx_start = g * 8
        byte_start = g * 3

        v0 = indices[..., idx_start + 0]
        v1 = indices[..., idx_start + 1]
        v2 = indices[..., idx_start + 2]
        v3 = indices[..., idx_start + 3]
        v4 = indices[..., idx_start + 4]
        v5 = indices[..., idx_start + 5]
        v6 = indices[..., idx_start + 6]
        v7 = indices[..., idx_start + 7]

        # Pack 8 values into 3 bytes
        packed[..., byte_start + 0] = (v0 | (v1 << 3) | (v2 << 6)).astype(np.uint8)
        packed[..., byte_start + 1] = ((v2 >> 2) | (v3 << 1) | (v4 << 4) | (v5 << 7)).astype(np.uint8)
        packed[..., byte_start + 2] = ((v5 >> 1) | (v6 << 2) | (v7 << 5)).astype(np.uint8)

    # Handle remainder (slow path for remaining values)
    if remainder > 0:
        start_idx = num_complete_groups * 8
        byte_start = num_complete_groups * 3

        for i in range(remainder):
            val = indices[..., start_idx + i]
            bit_pos = i * 3
            byte_pos = byte_start + bit_pos // 8
            bit_offset = bit_pos % 8

            if bit_offset <= 5:
                packed[..., byte_pos] |= (val << bit_offset).astype(np.uint8)
            else:
                bits_in_first = 8 - bit_offset
                packed[..., byte_pos] |= ((val << bit_offset) & 0xFF).astype(np.uint8)
                if byte_pos + 1 < num_bytes:
                    packed[..., byte_pos + 1] |= (val >> bits_in_first).astype(np.uint8)

    return packed


def unpack_3bit(packed: np.ndarray, N: int) -> np.ndarray:
    """Unpack uint8 -> 3-bit indices (vectorized).

    Args:
        packed: (..., (N*3+7)//8) uint8 array
        N: original last dimension

    Returns:
        indices: (..., N) uint8 array
    """
    # For 3-bit: 8 values fit in 3 bytes
    # Process in chunks of 8 values
    shape = packed.shape[:-1]

    # Calculate how many complete groups of 8 we can unpack
    num_complete_groups = N // 8
    remainder = N % 8

    indices = np.zeros((*shape, N), dtype=np.uint8)

    # Unpack complete groups of 8 values (3 bytes each)
    for g in range(num_complete_groups):
        byte_start = g * 3
        byte_end = byte_start + 3

        if byte_end <= packed.shape[-1]:
            b0 = packed[..., byte_start]
            b1 = packed[..., byte_start + 1] if byte_start + 1 < packed.shape[-1] else np.zeros_like(b0)
            b2 = packed[..., byte_start + 2] if byte_start + 2 < packed.shape[-1] else np.zeros_like(b0)

            # Extract 8 values from 3 bytes
            indices[..., g*8 + 0] = b0 & 0x07
            indices[..., g*8 + 1] = (b0 >> 3) & 0x07
            indices[..., g*8 + 2] = ((b0 >> 6) | (b1 << 2)) & 0x07
            indices[..., g*8 + 3] = (b1 >> 1) & 0x07
            indices[..., g*8 + 4] = (b1 >> 4) & 0x07
            indices[..., g*8 + 5] = ((b1 >> 7) | (b2 << 1)) & 0x07
            indices[..., g*8 + 6] = (b2 >> 2) & 0x07
            indices[..., g*8 + 7] = (b2 >> 5) & 0x07

    # Handle remainder
    if remainder > 0:
        start_idx = num_complete_groups * 8
        byte_start = num_complete_groups * 3

        # Use slow path for remainder (small number of values)
        for i in range(remainder):
            bit_pos = i * 3
            byte_pos = byte_start + bit_pos // 8
            bit_offset = bit_pos % 8

            if byte_pos < packed.shape[-1]:
                val = (packed[..., byte_pos] >> bit_offset) & 0x07
                if bit_offset > 5 and byte_pos + 1 < packed.shape[-1]:
                    val |= (packed[..., byte_pos + 1] << (8 - bit_offset)) & 0x07
                indices[..., start_idx + i] = val

    return indices


def pack_4bit(indices: np.ndarray) -> np.ndarray:
    """Pack 4-bit indices (0-15) into uint8, 2 per byte.

    Layout: byte = lo_nibble | (hi_nibble << 4)

    Args:
        indices: (..., N) array with values in [0, 15], N must be even

    Returns:
        packed: (..., N//2) uint8 array
    """
    assert indices.shape[-1] % 2 == 0, "Last dim must be even for 4-bit packing"

    lo = indices[..., 0::2].astype(np.uint8)
    hi = indices[..., 1::2].astype(np.uint8)

    return lo | (hi << 4)


def unpack_4bit(packed: np.ndarray, N: int) -> np.ndarray:
    """Unpack uint8 -> 4-bit indices.

    Args:
        packed: (..., N//2) uint8 array
        N: original last dimension

    Returns:
        indices: (..., N) uint8 array
    """
    lo = (packed & 0x0F).astype(np.uint8)
    hi = ((packed >> 4) & 0x0F).astype(np.uint8)

    result = np.stack([lo, hi], axis=-1)
    return result.reshape(*packed.shape[:-1], N)


def pack_bits(indices: np.ndarray, bit_width: int) -> np.ndarray:
    """Pack n-bit indices into compact byte array.

    Args:
        indices: (N, d) array with values in [0, 2^bit_width)
        bit_width: 2, 3, or 4

    Returns:
        packed: (N, d_packed) uint8 array
    """
    if bit_width == 2:
        # Pad to multiple of 4 if needed
        N, d = indices.shape
        if d % 4 != 0:
            pad_width = 4 - (d % 4)
            indices = np.pad(indices, ((0, 0), (0, pad_width)), constant_values=0)
        return pack_2bit(indices)
    elif bit_width == 3:
        return pack_3bit(indices)
    elif bit_width == 4:
        # Pad to even if needed
        N, d = indices.shape
        if d % 2 != 0:
            indices = np.pad(indices, ((0, 0), (0, 1)), constant_values=0)
        return pack_4bit(indices)
    else:
        raise ValueError(f"Unsupported bit_width: {bit_width}")


def unpack_bits(packed: np.ndarray, bit_width: int, shape: tuple) -> np.ndarray:
    """Unpack n-bit indices from compact byte array.

    Args:
        packed: (N, d_packed) uint8 array
        bit_width: 2, 3, or 4
        shape: (N, d) original shape

    Returns:
        indices: (N, d) uint8 array
    """
    N, d = shape

    if bit_width == 2:
        d_padded = ((d + 3) // 4) * 4  # Round up to multiple of 4
        result = unpack_2bit(packed, d_padded)
        return result[:, :d]  # Remove padding
    elif bit_width == 3:
        result = unpack_3bit(packed, d)
        return result[:, :d]
    elif bit_width == 4:
        d_padded = ((d + 1) // 2) * 2  # Round up to even
        result = unpack_4bit(packed, d_padded)
        return result[:, :d]  # Remove padding
    else:
        raise ValueError(f"Unsupported bit_width: {bit_width}")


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

    def quantize(self, vectors: np.ndarray, pack: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """
        Quantize vectors to b-bit indices.

        Paper Algorithm 1: QUANT_mse(x)

        Args:
            vectors: (N, d) float32 array
            pack: if True, pack bits for memory efficiency

        Returns:
            indices: packed 1D uint8 array (if pack=True) or (N, d) uint8 array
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

        # Pack bits if requested
        if pack:
            indices = pack_bits(indices, self.bit_width)

        return indices, norms.squeeze()

    def dequantize(self, indices: np.ndarray, norms: np.ndarray, shape: tuple = None) -> np.ndarray:
        """
        Dequantize indices back to vectors.

        Paper Algorithm 1: DEQUANT_mse(idx)

        Args:
            indices: packed uint8 array or (N, d) uint8 array
            norms: (N,) float32 array
            shape: (N, d) original shape if indices are packed

        Returns:
            vectors: (N, d) float32 array
        """
        # Check if indices are packed by checking last dimension
        if indices.ndim == 2 and indices.shape[1] != self.dimension:
            # Indices are packed, need to unpack
            assert shape is not None, "shape required for packed indices"
            indices = unpack_bits(indices, self.bit_width, shape)
        elif indices.ndim == 1:
            # Also packed (flat array)
            assert shape is not None, "shape required for packed indices"
            indices = unpack_bits(indices, self.bit_width, shape)

        N, d = indices.shape
        assert d == self.dimension, f"Expected dimension {self.dimension}, got {d}"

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
