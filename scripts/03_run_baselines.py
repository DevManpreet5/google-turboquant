"""
Run baseline methods: full precision + FAISS Product Quantization.
"""

import numpy as np
import sys
from pathlib import Path
import time
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from turboquant_protein.metrics import brute_force_search, compute_recall_at_k


def run_full_precision_baseline(database: np.ndarray, queries: np.ndarray, k: int = 10):
    """Full precision (fp32) baseline"""
    print(f"\n{'='*60}")
    print(f"Full Precision Baseline (fp32)")
    print(f"{'='*60}")

    N_db, d = database.shape
    original_size = database.nbytes / 1024**2

    true_neighbors, true_distances, search_time = brute_force_search(queries, database, k=k)

    results = {
        'method': 'full_precision',
        'bits_per_dim': 32,
        'recall@1': 1.0,
        'recall@10': 1.0,
        'search_time': search_time,
        'size_mb': original_size,
    }

    print(f"  Memory: {original_size:.1f} MB")
    print(f"  Search time: {search_time:.2f}s")

    return results, true_neighbors


def run_faiss_pq_baseline(database: np.ndarray, queries: np.ndarray, true_neighbors: np.ndarray,
                          nbits: int = 4, k: int = 10):
    """FAISS Product Quantization baseline"""
    try:
        import faiss
    except ImportError:
        print("FAISS not installed, skipping PQ baseline")
        print("Install with: uv pip install faiss-cpu")
        return None

    print(f"\n{'='*60}")
    print(f"FAISS Product Quantization ({nbits}-bit)")
    print(f"{'='*60}")

    N_db, d = database.shape

    # Create PQ index
    # Split dimension into m subvectors, quantize each to nbits
    m = min(d // 4, 256)  # Number of subquantizers
    print(f"  Using {m} subquantizers, {nbits} bits each")

    index = faiss.IndexPQ(d, m, nbits)

    # Train and add
    print("  Training...")
    start = time.time()
    index.train(database)
    index.add(database)
    train_time = time.time() - start

    # Search
    print("  Searching...")
    start = time.time()
    distances, pred_neighbors = index.search(queries, k)
    search_time = time.time() - start

    # Compute recall
    recall_1 = compute_recall_at_k(true_neighbors, pred_neighbors, k=1)
    recall_10 = compute_recall_at_k(true_neighbors, pred_neighbors, k=10)

    # Estimate size
    # PQ stores m * 2^nbits * d/m floats for codebooks + N_db * m * nbits/8 bytes for codes
    codebook_size = m * (2**nbits) * (d / m) * 4  # float32
    codes_size = N_db * m * nbits / 8
    total_size = (codebook_size + codes_size) / 1024**2  # MB

    results = {
        'method': f'faiss_pq_{nbits}bit',
        'bits_per_dim': nbits * m / d,
        'recall@1': float(recall_1),
        'recall@10': float(recall_10),
        'train_time': train_time,
        'search_time': search_time,
        'size_mb': total_size,
    }

    print(f"  Recall@1: {recall_1:.4f}")
    print(f"  Recall@10: {recall_10:.4f}")
    print(f"  Train time: {train_time:.2f}s")
    print(f"  Search time: {search_time:.2f}s")
    print(f"  Memory: {total_size:.1f} MB")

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

    # Run baselines
    all_results = []

    # Full precision
    fp_results, true_neighbors = run_full_precision_baseline(database, queries, k=10)
    all_results.append(fp_results)

    # FAISS PQ
    for nbits in [4, 8]:
        pq_results = run_faiss_pq_baseline(database, queries, true_neighbors, nbits=nbits, k=10)
        if pq_results:
            all_results.append(pq_results)

    # Save results
    output_file = results_dir / "baseline_results.json"
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n✓ Results saved to: {output_file}")
