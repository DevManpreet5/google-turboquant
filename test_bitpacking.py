"""Test bit packing correctness for 2-bit, 3-bit, 4-bit."""

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / 'src'))

from turboquant_protein.quantize import pack_bits, unpack_bits


def test_bitpacking():
    """Test bit packing/unpacking correctness."""
    print("Testing bit packing...")

    for bit_width in [2, 3, 4]:
        print(f"\n  Testing {bit_width}-bit packing...")

        # Create test data
        N, d = 1000, 1280
        max_val = (1 << bit_width) - 1
        indices = np.random.randint(0, max_val + 1, (N, d), dtype=np.uint8)

        # Pack
        packed = pack_bits(indices, bit_width)

        # Unpack
        unpacked = unpack_bits(packed, bit_width, (N, d))

        # Verify
        if not np.array_equal(indices, unpacked):
            print(f"    ❌ FAILED! Mismatch found")
            print(f"       First mismatch at:", np.where(indices != unpacked))
            return False

        # Check size
        original_bytes = indices.nbytes
        packed_bytes = packed.nbytes
        theoretical_bytes = (N * d * bit_width + 7) // 8

        compression_ratio = original_bytes / packed_bytes

        print(f"    Original: {original_bytes:,} bytes")
        print(f"    Packed: {packed_bytes:,} bytes")
        print(f"    Theoretical: {theoretical_bytes:,} bytes")
        print(f"    Compression: {compression_ratio:.2f}×")
        print(f"    ✓ Correctness verified")

    print("\n✅ All bit packing tests passed!")
    return True


if __name__ == "__main__":
    success = test_bitpacking()
    sys.exit(0 if success else 1)
