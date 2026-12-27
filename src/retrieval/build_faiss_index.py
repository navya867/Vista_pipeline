
from pathlib import Path

import numpy as np
import faiss


ROOT_DIR = Path(__file__).resolve().parents[2]

EMBEDDING_PATH = ROOT_DIR / "outputs/embeddings/clip_image_embeddings.npy"
INDEX_DIR = ROOT_DIR / "outputs/indexes"

INDEX_DIR.mkdir(parents=True, exist_ok=True)

INDEX_PATH = INDEX_DIR / "product_image.index"


def build_index():

    print("Loading CLIP embeddings...")

    embeddings = np.load(EMBEDDING_PATH).astype(np.float32)

    print("Embedding shape:", embeddings.shape)

    # Normalized vectors + inner product = cosine similarity
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    print("Building FAISS index...")
    index.add(embeddings)

    faiss.write_index(index, str(INDEX_PATH))

    print("\nFAISS index created successfully!")
    print("Total indexed images:", index.ntotal)
    print("Embedding dimension:", index.d)
    print("Saved index:", INDEX_PATH)


if __name__ == "__main__":
    build_index()
