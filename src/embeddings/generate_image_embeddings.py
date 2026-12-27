
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import clip

from PIL import Image
from tqdm import tqdm


# Project paths
ROOT_DIR = Path(__file__).resolve().parents[2]

METADATA_PATH = ROOT_DIR / "data/processed/image_metadata.csv"
EMBEDDING_DIR = ROOT_DIR / "outputs/embeddings"

EMBEDDING_DIR.mkdir(parents=True, exist_ok=True)

EMBEDDING_PATH = EMBEDDING_DIR / "clip_image_embeddings.npy"
IMAGE_IDS_PATH = EMBEDDING_DIR / "image_ids.npy"


def generate_embeddings():

    device = "cpu"

    print("Loading image metadata...")
    metadata = pd.read_csv(METADATA_PATH)

    print("Total images:", len(metadata))

    print("Loading CLIP ViT-B/32...")
    model, preprocess = clip.load(
        "ViT-B/32",
        device=device,
        jit=False
    )

    model.eval()

    embeddings = []
    valid_image_ids = []

    print("Generating image embeddings...")

    with torch.no_grad():

        for _, row in tqdm(metadata.iterrows(), total=len(metadata)):

            image_path = ROOT_DIR / row["image_path"]

            try:
                image = Image.open(image_path).convert("RGB")
                image_tensor = preprocess(image).unsqueeze(0).to(device)

                image_embedding = model.encode_image(image_tensor)

                image_embedding = image_embedding / image_embedding.norm(
                    dim=-1,
                    keepdim=True
                )

                embeddings.append(
                    image_embedding.cpu().numpy().squeeze(0)
                )

                valid_image_ids.append(row["image_id"])

            except Exception as error:
                print(f"\nSkipping {image_path}: {error}")

    embeddings = np.array(embeddings, dtype=np.float32)
    valid_image_ids = np.array(valid_image_ids)

    np.save(EMBEDDING_PATH, embeddings)
    np.save(IMAGE_IDS_PATH, valid_image_ids)

    print("\nEmbedding generation completed!")
    print("Embedding shape:", embeddings.shape)
    print("Image IDs shape:", valid_image_ids.shape)
    print("Saved embeddings:", EMBEDDING_PATH)
    print("Saved image IDs:", IMAGE_IDS_PATH)


if __name__ == "__main__":
    generate_embeddings()
