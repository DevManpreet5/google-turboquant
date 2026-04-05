"""
Run TurboQuant on protein embeddings and measure performance.
"""

import numpy as np
import sys
from pathlib import Path
import time
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from turboquant_protein.quantize import TurboQuantizer, compute_mse, compute_theoretical_mse_bound
from turboquant_protein.metrics import brute_force_search, compute_recall_at_k


def run_turboquant_benchmark(database: np.ndarray, queries: np.ndarray, bit_width: int, k: int = 10):
    """
    Run TurboQuant and measure performance.

    Args:
        database: (N_db, d) database vectors
        queries: (N_q, d) query vectors
        bit_width: Bits per coordinate
        k: Number of nearest neighbors

    Returns:
        results: Dict with metrics
    """
    print(f"\n{'='*60}")
    print(f"TurboQuant {bit_width}-bit")
    print(f"{'='*60}")

    N_db, d = database.shape
    N_q = queries.shape[0]

    # 1. Quantize database
    print(f"Quantizing {N_db} vectors ({d}d) with {bit_width} bits...")
    quantizer = TurboQuantizer(dimension=d, bit_width=bit_width, seed=42)

    start = time.time()
    db_indices, db_norms = quantizer.quantize(database)
    quantize_time = time.time() - start

    # 2. Dequantize for search
    print(f"Dequantizing...")
    start = time.time()
    db_reconstructed = quantizer.dequantize(db_indices, db_norms, shape=(N_db, d))
    dequantize_time = time.time() - start

    # 3. Measure reconstruction error
    mse = compute_mse(database, db_reconstructed)
    theoretical_bound = compute_theoretical_mse_bound(bit_width)
    gap_from_optimal = mse / (1 / 4**bit_width)  # Lower bound from Theorem 3

    print(f"MSE: {mse:.6f}")
    print(f"Theoretical bound (Theorem 1): {theoretical_bound:.6f}")
    print(f"Gap from optimal: {gap_from_optimal:.2f}x")

    # 4. Search with quantized database
    print(f"Searching for {N_q} queries...")
    pred_neighbors, pred_distances, search_time = brute_force_search(queries, db_reconstructed, k=k)

    # 5. Compare to ground truth
    print(f"Computing ground truth...")
    true_neighbors, true_distances, _ = brute_force_search(queries, database, k=k)

    recall_1 = compute_recall_at_k(true_neighbors, pred_neighbors, k=1)
    recall_10 = compute_recall_at_k(true_neighbors, pred_neighbors, k=10)

    # 6. Memory usage
    original_size = database.nbytes / 1024**2  # MB
    quantized_size = (db_indices.nbytes + db_norms.nbytes) / 1024**2
    compression_ratio = original_size / quantized_size

    results = {
        'bit_width': bit_width,
        'mse': float(mse),
        'mse_theoretical_bound': float(theoretical_bound),
        'gap_from_optimal': float(gap_from_optimal),
        'recall@1': float(recall_1),
        'recall@10': float(recall_10),
        'quantize_time': quantize_time,
        'search_time': search_time,
        'original_size_mb': original_size,
        'quantized_size_mb': quantized_size,
        'compression_ratio': compression_ratio,
    }

    print(f"\nResults:")
    print(f"  MSE: {mse:.6f} (theory: {theoretical_bound:.6f}, gap: {gap_from_optimal:.2f}x)")
    print(f"  Recall@1: {recall_1:.4f}")
    print(f"  Recall@10: {recall_10:.4f}")
    print(f"  Quantize time: {quantize_time:.2f}s")
    print(f"  Search time: {search_time:.2f}s")
    print(f"  Memory: {original_size:.1f} MB → {quantized_size:.1f} MB ({compression_ratio:.1f}x)")

    return results


if __name__ == "__main__":
    # Load data
    project_root = Path(__file__).parent.parent
    data_dir = project_root / "data"
    results_dir = project_root / "results"
    results_dir.mkdir(exist_ok=True)

    print("Loading data...")
    database = np.load(data_dir / "database.npy")
    queries = np.load(data_dir / "queries.npy")
    print(f"Database: {database.shape}")
    print(f"Queries: {queries.shape}")

    # Run benchmarks for different bit widths
    all_results = []
    for bit_width in [2, 3, 4]:
        results = run_turboquant_benchmark(database, queries, bit_width=bit_width, k=10)
        all_results.append(results)

    # Save results
    output_file = results_dir / "turboquant_results.json"
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n✓ Results saved to: {output_file}")
