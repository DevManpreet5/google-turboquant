"""
Download protein dataset, generate embeddings with ESM-2, and perform operations.
"""

import numpy as np
import h5py
from pathlib import Path
from datasets import load_dataset
import torch
from transformers import AutoTokenizer, EsmModel


def download_protein_sequences(num_samples: int = 100_000) -> list[str]:
    """Download protein sequences from ConvergeBio/uniref90 dataset."""
    print(f"Downloading {num_samples} protein sequences from ConvergeBio/uniref90...")

    ds = load_dataset("ConvergeBio/uniref90", split="train", streaming=True)

    sequences = []
    for i, item in enumerate(ds):
        if i >= num_samples:
            break

        seq = item.get('sequence') or item.get('seq') or item.get('Sequence')
        if seq:
            sequences.append(seq)

        if (i + 1) % 10000 == 0:
            print(f"  Loaded {i + 1} sequences...")

    print(f"✓ Downloaded {len(sequences)} protein sequences")
    return sequences


def generate_embeddings(sequences: list[str], model_name: str = "facebook/esm2_t33_650M_UR50D") -> np.ndarray:
    """Generate ESM-2 protein embeddings."""
    print(f"\nLoading ESM-2 model: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = EsmModel.from_pretrained(model_name)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()

    print(f"Model loaded on {device}")
    print(f"Generating embeddings for {len(sequences)} proteins...")

    embeddings = []
    batch_size = 8

    for i in range(0, len(sequences), batch_size):
        batch = sequences[i:i+batch_size]

        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=512)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            batch_embs = outputs.last_hidden_state.mean(dim=1).cpu().numpy()
            embeddings.append(batch_embs)

        if (i // batch_size) % 100 == 0:
            print(f"  Processed {i}/{len(sequences)} proteins...")

    embeddings = np.vstack(embeddings).astype(np.float32)
    print(f"✓ Generated {len(embeddings)} embeddings with shape {embeddings.shape}")

    return embeddings


def perform_embedding_operations(embeddings: np.ndarray):
    """Perform analysis operations on embeddings."""
    print("\n" + "="*50)
    print("EMBEDDING OPERATIONS")
    print("="*50)

    # 1. Basic statistics
    print("\n1. Basic Statistics:")
    print(f"   Shape: {embeddings.shape}")
    print(f"   Mean: {embeddings.mean():.4f}")
    print(f"   Std: {embeddings.std():.4f}")
    print(f"   Min: {embeddings.min():.4f}")
    print(f"   Max: {embeddings.max():.4f}")

    # 2. Normalize embeddings
    print("\n2. L2 Normalization:")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normalized_embeddings = embeddings / norms
    print(f"   Normalized shape: {normalized_embeddings.shape}")
    print(f"   Norm after normalization: {np.linalg.norm(normalized_embeddings[0]):.4f}")

    # 3. Similarity analysis
    print("\n3. Similarity Analysis (first 5 proteins):")
    sample_embeddings = normalized_embeddings[:5]
    similarity_matrix = sample_embeddings @ sample_embeddings.T
    print(f"   Similarity matrix shape: {similarity_matrix.shape}")
    print(f"   Similarity matrix:\n{similarity_matrix}")

    # 4. Dimensionality reduction with PCA
    print("\n4. PCA Dimensionality Reduction:")
    from sklearn.decomposition import PCA

    pca = PCA(n_components=128)
    reduced_embeddings = pca.fit_transform(embeddings)
    explained_variance = pca.explained_variance_ratio_.sum()

    print(f"   Original dimension: {embeddings.shape[1]}")
    print(f"   Reduced dimension: {reduced_embeddings.shape[1]}")
    print(f"   Explained variance: {explained_variance:.4f}")

    # 5. Clustering
    print("\n5. K-Means Clustering:")
    from sklearn.cluster import KMeans

    n_clusters = 10
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(embeddings)

    print(f"   Number of clusters: {n_clusters}")
    print(f"   Cluster distribution:")
    unique, counts = np.unique(labels, return_counts=True)
    for cluster_id, count in zip(unique, counts):
        print(f"     Cluster {cluster_id}: {count} proteins")

    # 6. Nearest neighbors search
    print("\n6. Nearest Neighbor Search:")
    query_idx = 0
    query = normalized_embeddings[query_idx:query_idx+1]

    similarities = (normalized_embeddings @ query.T).squeeze()
    top_k = 5
    top_indices = np.argsort(similarities)[-top_k:][::-1]

    print(f"   Query protein index: {query_idx}")
    print(f"   Top {top_k} most similar proteins:")
    for rank, idx in enumerate(top_indices):
        print(f"     Rank {rank+1}: protein {idx}, similarity = {similarities[idx]:.4f}")

    return {
        'normalized': normalized_embeddings,
        'reduced': reduced_embeddings,
        'clusters': labels,
        'pca': pca,
        'kmeans': kmeans
    }


def save_embeddings(embeddings: np.ndarray, output_file: Path, model_name: str):
    """Save embeddings to HDF5 file."""
    N, d = embeddings.shape

    with h5py.File(output_file, 'w') as f:
        f.create_dataset('embeddings', data=embeddings)
        f.attrs['num_vectors'] = N
        f.attrs['dimension'] = d
        f.attrs['source'] = 'ESM-2 protein embeddings'
        f.attrs['model'] = model_name

    print(f"\n✓ Saved embeddings: {output_file}")
    print(f"  Size: {output_file.stat().st_size / 1024**2:.1f} MB")


def split_data(embeddings: np.ndarray, output_dir: Path, train_ratio: float = 0.9):
    """Split embeddings into database and query sets."""
    N = len(embeddings)
    N_db = int(N * train_ratio)

    database = embeddings[:N_db]
    queries = embeddings[N_db:]

    db_file = output_dir / 'database.npy'
    query_file = output_dir / 'queries.npy'

    np.save(db_file, database)
    np.save(query_file, queries)

    print(f"\nData split:")
    print(f"  Database: {db_file} - {database.shape}")
    print(f"  Queries:  {query_file} - {queries.shape}")

    return db_file, query_file


if __name__ == "__main__":
    project_root = Path(__file__).parent.parent
    data_dir = project_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download protein sequences (100k to match paper scale)
    sequences = download_protein_sequences(num_samples=100_000)

    # 2. Generate embeddings using ESM-2
    model_name = "facebook/esm2_t33_650M_UR50D"
    embeddings = generate_embeddings(sequences, model_name)

    # 3. Perform operations on embeddings
    operations_results = perform_embedding_operations(embeddings)

    # 4. Save embeddings
    N, d = embeddings.shape
    embeddings_file = data_dir / f"esm2_embeddings_{N}_{d}d.h5"
    save_embeddings(embeddings, embeddings_file, model_name)

    # 5. Split into database and queries
    split_data(embeddings, data_dir, train_ratio=0.9)

    print("\n" + "="*50)
    print("✓ COMPLETE!")
    print("="*50)
