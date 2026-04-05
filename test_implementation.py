"""
Quick test to verify TurboQuant implementation works correctly.
"""

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from turboquant_protein.quantize import TurboQuantizer, compute_mse, compute_theoretical_mse_bound


def test_turboquant():
    print("="*60)
    print("Testing TurboQuant Implementation")
    print("="*60)

    # Generate test data
    np.random.seed(42)
    N, d = 1000, 1024  # 1024 = power of 2 for Hadamard
    vectors = np.random.randn(N, d).astype(np.float32)

    # Normalize to unit norm (as paper assumes)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / norms

    print(f"\nTest data: {vectors.shape}, mean norm: {np.linalg.norm(vectors, axis=1).mean():.3f}")

    # Test different bit-widths
    for bit_width in [2, 3, 4]:
        print(f"\n{'='*60}")
        print(f"Testing {bit_width}-bit quantization")
        print(f"{'='*60}")

        # Quantize
        quantizer = TurboQuantizer(dimension=d, bit_width=bit_width, rotation="hadamard")
        indices, stored_norms = quantizer.quantize(vectors)

        print(f"Indices shape: {indices.shape}, dtype: {indices.dtype}")
        print(f"Norms shape: {stored_norms.shape}")

        # Dequantize
        reconstructed = quantizer.dequantize(indices, stored_norms)
        print(f"Reconstructed shape: {reconstructed.shape}")

        # Measure error
        mse = compute_mse(vectors, reconstructed)
        theoretical_bound = compute_theoretical_mse_bound(bit_width)
        gap = mse / (1 / 4**bit_width)

        print(f"\nResults:")
        print(f"  MSE: {mse:.6f}")
        print(f"  Theoretical bound: {theoretical_bound:.6f}")
        print(f"  Gap from optimal: {gap:.2f}x")
        print(f"  Within bound? {mse <= theoretical_bound}")

        # Verify norm preservation
        recon_norms = np.linalg.norm(reconstructed, axis=1)
        norm_error = np.mean(np.abs(recon_norms - stored_norms))
        print(f"  Norm preservation error: {norm_error:.6f}")

        # Basic sanity checks
        assert indices.min() >= 0 and indices.max() < 2**bit_width, "Indices out of range"
        assert mse < 1.0, f"MSE too large: {mse}"
        assert mse < theoretical_bound * 1.5, f"MSE exceeds bound by too much"

    print(f"\n{'='*60}")
    print("✓ All tests passed!")
    print(f"{'='*60}")


if __name__ == "__main__":
    test_turboquant()
