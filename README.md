# TurboQuant on Real Embeddings - Paper Validation

**Replicate Google's TurboQuant paper on real embedding data.**

Paper: [TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate](https://arxiv.org/abs/2504.19874) (Zandieh et al., Google Research, 2025)

## Goal

Validate TurboQuant works on real data and beats FAISS Product Quantization.

## Target Results

```
Dataset: ESM-2 Protein Embeddings (100K proteins, 1280d)
Model: facebook/esm2_t33_650M_UR50D (Meta AI)
Task: Top-10 nearest neighbor search (protein similarity)

Method              | Bits | Recall@10 | Memory | MSE vs Theory
--------------------|------|-----------|--------|---------------
Full precision (fp32)|  32  |   100%    | 512 MB | -
FAISS PQ (4-bit)    |   4  |   ~90%    | 128 MB | -
TurboQuant (4-bit)  |   4  |   >95%    | 128 MB | within 2.7x optimal
```

## Implementation

Using actual Google implementation from `turboquant-model`:

✓ **Lloyd-Max codebook** for N(0,1) after rotation
✓ **Hadamard rotation** (O(d log d)) or QR (O(d²))
✓ **Algorithm 1** from paper Section 3.1

## Quick Start

```bash
cd /Users/s/Desktop/turboquant/turboquant-protein

# Setup
uv venv && source .venv/bin/activate
uv pip install -e ".[all]"

# Run
python scripts/01_download_data.py
python scripts/02_run_turboquant.py
python scripts/03_run_baselines.py
python scripts/04_compare.py
```

## Implementation Details

### Algorithm 1 (MSE-Optimal TurboQuant)

**Quantization**:
```python
1. Normalize: norm = ||x||, x = x / norm
2. Rotate: y = Π @ x  (Hadamard or QR)
3. Scale: y = y * sqrt(d)  # N(0, 1/d) → N(0,1)
4. Quantize: idx[i] = argmin_k |y[i] - codebook[k]|
Output: idx, norm
```

**Dequantization**:
```python
1. Lookup: y = codebook[idx]
2. Scale: y = y / sqrt(d)  # N(0,1) → N(0, 1/d)
3. Inverse rotate: x = Π^T @ y
4. Rescale: x = x * norm
Output: x
```

### Rotation Methods

| Method | Time | Space | Constraint |
|--------|------|-------|------------|
| **Hadamard** | O(d log d) | O(d) | d = power of 2 |
| **QR** | O(d²) | O(d²) | any d |

### Theoretical Guarantees (Theorem 1)

For unit-norm vectors, b-bit quantization:

**MSE bound**: `E[||x - x̃||²] ≤ √(3π)/2 · 1/4^b`

| Bits | Theory | Actual (expected) |
|------|--------|-------------------|
| 1    | 0.36   | ~0.36            |
| 2    | 0.117  | ~0.117           |
| 3    | 0.03   | ~0.03            |
| 4    | 0.009  | ~0.009           |

**Gap from optimal**: ~2.7x (proven in Theorem 3)

## Project Structure

```
turboquant-protein/
├── README.md
├── src/turboquant_protein/
│   ├── codebook.py      # Lloyd-Max for N(0,1)
│   ├── rotation.py      # Hadamard/QR rotation
│   ├── quantize.py      # Algorithm 1 implementation
│   └── metrics.py       # Recall@k evaluation
├── scripts/
│   ├── 01_download_data.py    # Get real embeddings
│   ├── 02_run_turboquant.py   # Run TurboQuant (2,3,4 bits)
│   ├── 03_run_baselines.py    # FAISS PQ + full precision
│   └── 04_compare.py          # Generate results table
└── results/
    ├── turboquant_results.json
    ├── baseline_results.json
    └── final_comparison.txt
```

## References

- **Paper**: Zandieh et al. "TurboQuant" (Google Research, 2025)
- **Implementation**: `turboquant-model` repo by Google
- **Theory**: Shannon lower bound, Yao's minimax principle
