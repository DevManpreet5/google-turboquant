"""
Generate ESM-2 embeddings for annotated protein sequences.
"""

import numpy as np
import torch
from transformers import AutoTokenizer, EsmModel
from pathlib import Path
import json
from tqdm import tqdm


def load_annotated_sequences(data_dir):
    """Load annotated protein sequences."""
    sequences_file = data_dir / 'biological_validation' / 'annotated_sequences.txt'
    annotations_file = data_dir / 'biological_validation' / 'annotations.json'

    with open(sequences_file, 'r') as f:
        sequences = [line.strip() for line in f if line.strip()]

    with open(annotations_file, 'r') as f:
        annotations = json.load(f)

    print(f"Loaded {len(sequences)} sequences with annotations")
    return sequences, annotations


def generate_embeddings(sequences, model_name="facebook/esm2_t33_650M_UR50D", batch_size=8):
    """Generate ESM-2 embeddings."""
    print(f"\nLoading ESM-2 model: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = EsmModel.from_pretrained(model_name)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()

    print(f"Model loaded on {device}")
    print(f"Generating embeddings for {len(sequences)} proteins...")

    embeddings = []

    for i in tqdm(range(0, len(sequences), batch_size), desc="Processing batches"):
        batch = sequences[i:i+batch_size]

        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=1024)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            batch_embs = outputs.last_hidden_state.mean(dim=1).cpu().numpy()
            embeddings.append(batch_embs)

    embeddings = np.vstack(embeddings).astype(np.float32)
    print(f"✓ Generated {len(embeddings)} embeddings with shape {embeddings.shape}")

    return embeddings


def main():
    print("="*80)
    print("GENERATING ESM-2 EMBEDDINGS FOR ANNOTATED PROTEINS")
    print("="*80)

    project_root = Path(__file__).parent.parent
    data_dir = project_root / 'data'

    # Load sequences
    sequences, annotations = load_annotated_sequences(data_dir)

    # Generate embeddings
    embeddings = generate_embeddings(sequences, batch_size=8)

    # Save embeddings
    output_file = data_dir / 'biological_validation' / 'embeddings.npy'
    np.save(output_file, embeddings)
    print(f"\n✓ Saved embeddings to {output_file}")
    print(f"  Shape: {embeddings.shape}")
    print(f"  Size: {output_file.stat().st_size / 1024**2:.1f} MB")

    print("\n" + "="*80)
    print("✅ COMPLETE!")
    print("="*80)


if __name__ == "__main__":
    main()
