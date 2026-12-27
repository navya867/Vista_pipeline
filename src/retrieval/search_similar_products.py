
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import clip
import faiss

from PIL import Image


ROOT_DIR = Path(__file__).resolve().parents[2]

INDEX_PATH = ROOT_DIR / "outputs/indexes/product_image.index"
IMAGE_IDS_PATH = ROOT_DIR / "outputs/embeddings/image_ids.npy"
METADATA_PATH = ROOT_DIR / "data/processed/image_metadata.csv"


class ProductImageRetriever:

    def __init__(self):

        self.device = "cpu"

        print("Loading CLIP...")
        self.model, self.preprocess = clip.load(
            "ViT-B/32",
            device=self.device,
            jit=False
        )
        self.model.eval()

        print("Loading FAISS index...")
        self.index = faiss.read_index(str(INDEX_PATH))

        self.image_ids = np.load(IMAGE_IDS_PATH)
        self.metadata = pd.read_csv(METADATA_PATH)

        # Ensure the metadata follows the same order as the indexed embeddings
        self.metadata = (
            self.metadata
            .set_index("image_id")
            .loc[self.image_ids]
            .reset_index()
        )

        print("Retriever ready!")
        print("Indexed images:", self.index.ntotal)

    def encode_query_image(self, image_path):

        image = Image.open(image_path).convert("RGB")

        image_tensor = (
            self.preprocess(image)
            .unsqueeze(0)
            .to(self.device)
        )

        with torch.no_grad():
            embedding = self.model.encode_image(image_tensor)

        embedding = embedding / embedding.norm(
            dim=-1,
            keepdim=True
        )

        return embedding.cpu().numpy().astype(np.float32)


    def search(self, query_image_path, top_k=5, candidate_k=20):

        query_embedding = self.encode_query_image(query_image_path)

        scores, indices = self.index.search(
            query_embedding,
            candidate_k
        )

        query_image_path = Path(query_image_path).resolve()

        query_rows = self.metadata[
            self.metadata["image_path"].apply(
                lambda p: (ROOT_DIR / p).resolve() == query_image_path
            )
        ]

        if query_rows.empty:
            query_product_id = None
        else:
            query_product_id = query_rows.iloc[0]["product_id"]

        results = self.metadata.iloc[indices[0]].copy()
        results["similarity_score"] = scores[0]

        # Exclude the query product itself
        if query_product_id is not None:
            results = results[
                results["product_id"] != query_product_id
            ]

        # Keep only the highest-ranked image for each product
        results = results.drop_duplicates(
            subset="product_id",
            keep="first"
        )

        return results.head(top_k).reset_index(drop=True)



if __name__ == "__main__":

    retriever = ProductImageRetriever()

    # Replace this with an image path from your project
    query_image = ROOT_DIR / "data/raw/images/18602872_1.jpg"

    results = retriever.search(query_image, top_k=5)

    print("\nTop matching products:\n")

    for rank, (_, row) in enumerate(results.iterrows(), start=1):

        print(f"\nRank: {rank}")
        print("Product:", row["title"])
        print("Category:", row["category"])
        print("Subcategory:", row["subcategory"])
        print("Similarity:", round(row["similarity_score"], 4))
        print("Image:", row["image_path"])
