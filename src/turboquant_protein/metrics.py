"""
Evaluation metrics for nearest neighbor search.
"""

import numpy as np
import time


def compute_recall_at_k(true_neighbors: np.ndarray, pred_neighbors: np.ndarray, k: int) -> float:
    """
    Compute recall@k for nearest neighbor search.

    Args:
        true_neighbors: (N, K) array of ground truth neighbor indices
        pred_neighbors: (N, K') array of predicted neighbor indices
        k: Number of top neighbors to consider

    Returns:
        recall: Fraction of true top-k neighbors found in predictions
    """
    N = true_neighbors.shape[0]
    true_top_k = true_neighbors[:, :k]
    pred_top_k = pred_neighbors[:, :k]

    recalls = []
    for i in range(N):
        true_set = set(true_top_k[i])
        pred_set = set(pred_top_k[i])
        recall = len(true_set.intersection(pred_set)) / k
        recalls.append(recall)

    return np.mean(recalls)


def brute_force_search(queries: np.ndarray, database: np.ndarray, k: int = 10, metric: str = 'inner_product') -> tuple:
    """
    Brute force nearest neighbor search (ground truth).

    Args:
        queries: (N_q, d) query vectors
        database: (N_db, d) database vectors
        k: Number of neighbors
        metric: 'inner_product' (paper default) or 'l2' (Euclidean distance)

    Returns:
        indices: (N_q, k) indices of k nearest neighbors
        similarities: (N_q, k) inner products or negative distances
        search_time: Time taken in seconds
    """
    start = time.time()

    if metric == 'inner_product':
        # Normalize vectors to unit norm (for cosine similarity)
        queries_norm = queries / (np.linalg.norm(queries, axis=1, keepdims=True) + 1e-8)
        database_norm = database / (np.linalg.norm(database, axis=1, keepdims=True) + 1e-8)

        # Compute inner products: similarities[i, j] = <queries[i], database[j]>
        similarities = queries_norm @ database_norm.T

        # Find k nearest by MAXIMUM inner product
        indices = np.argsort(-similarities, axis=1)[:, :k]  # Note the negative for descending order
        sorted_similarities = np.take_along_axis(similarities, indices, axis=1)
    else:
        # L2 distance (original implementation)
        distances = np.sum(queries**2, axis=1, keepdims=True) + \
                    np.sum(database**2, axis=1) - \
                    2 * queries @ database.T

        # Find k nearest by MINIMUM distance
        indices = np.argsort(distances, axis=1)[:, :k]
        sorted_similarities = -np.take_along_axis(distances, indices, axis=1)  # Negative for consistency

    search_time = time.time() - start

    return indices, sorted_similarities, search_time
