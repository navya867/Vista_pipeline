from pathlib import Path
from html import escape
import os

import numpy as np
import pandas as pd
import faiss
import torch

from PIL import Image
from transformers import AutoImageProcessor, AutoModel


ROOT_DIR = Path(__file__).resolve().parents[2]

METADATA_PATH = ROOT_DIR / "data/processed/image_metadata.csv"
EMBEDDINGS_PATH = ROOT_DIR / "outputs/embeddings/clip_image_embeddings.npy"
IMAGE_IDS_PATH = ROOT_DIR / "outputs/embeddings/image_ids.npy"

OUTPUT_DIR = ROOT_DIR / "outputs/evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUTPUT_DIR / "dinov2_visual_review.csv"
HTML_PATH = OUTPUT_DIR / "dinov2_visual_review.html"

RANDOM_SEED = 42
CANDIDATE_K = 50
REVIEW_K = 10

MODEL_NAME = "facebook/dinov2-small"
DEVICE = "cpu"
BATCH_SIZE = 8


def load_data():

    metadata = pd.read_csv(METADATA_PATH)
    embeddings = np.load(EMBEDDINGS_PATH).astype(np.float32)
    image_ids = np.load(IMAGE_IDS_PATH)

    metadata = (
        metadata
        .set_index("image_id")
        .loc[image_ids]
        .reset_index()
    )

    if len(metadata) != len(embeddings):
        raise ValueError("Metadata and embedding counts do not match.")

    return metadata, embeddings


def create_product_split(metadata):

    rng = np.random.default_rng(RANDOM_SEED)

    train_products = []
    test_products = []

    for category, group in metadata.groupby("category"):

        product_ids = (
            group["product_id"]
            .drop_duplicates()
            .to_numpy(copy=True)
        )

        rng.shuffle(product_ids)

        test_count = max(1, round(len(product_ids) * 0.20))

        test_products.extend(product_ids[:test_count])
        train_products.extend(product_ids[test_count:])

    return set(train_products), set(test_products)


def load_dinov2():

    print("\nLoading pretrained DINOv2...")

    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)

    model.to(DEVICE)
    model.eval()

    print("DINOv2 loaded successfully!")

    return processor, model


def generate_dinov2_embeddings(metadata, processor, model):

    print("\nGenerating DINOv2 embeddings for dataset images...")

    image_paths = metadata["image_path"].tolist()

    all_embeddings = []

    for start in range(0, len(image_paths), BATCH_SIZE):

        batch_paths = image_paths[start:start + BATCH_SIZE]

        images = []

        for image_path in batch_paths:

            full_path = ROOT_DIR / image_path

            with Image.open(full_path) as image:
                images.append(image.convert("RGB"))

        inputs = processor(
            images=images,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(DEVICE)
            for key, value in inputs.items()
        }

        with torch.no_grad():

            outputs = model(**inputs)

            # CLS token represents the global image embedding
            features = outputs.last_hidden_state[:, 0]

            features = torch.nn.functional.normalize(
                features,
                p=2,
                dim=1
            )

        all_embeddings.append(features.cpu().numpy())

        print(
            f"Processed {min(start + BATCH_SIZE, len(image_paths))}"
            f"/{len(image_paths)} images"
        )

    return np.vstack(all_embeddings).astype(np.float32)


def generate_html(review_df):

    sections = []

    for query_id, group in review_df.groupby(
        "query_product_id",
        sort=False
    ):

        first = group.iloc[0]

        query_image = os.path.relpath(
            ROOT_DIR / first["query_image_path"],
            OUTPUT_DIR
        ).replace("\\", "/")

        cards = []

        for _, row in group.sort_values("dinov2_rank").iterrows():

            candidate_image = os.path.relpath(
                ROOT_DIR / row["image_path"],
                OUTPUT_DIR
            ).replace("\\", "/")

            cards.append(f"""
                <div class="candidate">
                    <img src="{escape(candidate_image)}">
                    <p><b>DINOv2 rank:</b> {int(row['dinov2_rank'])}</p>
                    <p><b>CLIP rank:</b> {int(row['clip_rank'])}</p>
                    <p><b>Product:</b> {escape(str(row['title']))}</p>
                    <p><b>Subcategory:</b> {escape(str(row['subcategory']))}</p>
                    <p><b>DINOv2 score:</b> {row['dinov2_score']:.4f}</p>
                </div>
            """)

        sections.append(f"""
            <section>
                <h2>{escape(str(first['query_title']))}</h2>
                <p>
                    Category: {escape(str(first['query_category']))}
                    |
                    Subcategory: {escape(str(first['query_subcategory']))}
                </p>

                <div class="query">
                    <div>
                        <h3>Query image</h3>
                        <img src="{escape(query_image)}">
                    </div>
                </div>

                <h3>Top 10 candidates (DINOv2 order)</h3>
                <div class="gallery">
                    {''.join(cards)}
                </div>
            </section>
        """)

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <title>DINOv2 Visual Review</title>

        <style>
            body {{
                font-family: Arial, sans-serif;
                margin: 25px;
                background: #f5f5f5;
            }}

            section {{
                background: white;
                padding: 20px;
                margin-bottom: 35px;
                border-radius: 10px;
            }}

            .query img {{
                width: 220px;
                height: 220px;
                object-fit: contain;
                background: white;
                border: 2px solid #444;
            }}

            .gallery {{
                display: grid;
                grid-template-columns: repeat(5, 1fr);
                gap: 15px;
            }}

            .candidate {{
                background: #fafafa;
                padding: 10px;
                border: 1px solid #ddd;
                border-radius: 8px;
            }}

            .candidate img {{
                width: 100%;
                height: 180px;
                object-fit: contain;
                background: white;
            }}

            .candidate p {{
                font-size: 13px;
                overflow-wrap: anywhere;
            }}
        </style>
    </head>

    <body>
        <h1>DINOv2 Reranking — Visual Review</h1>

        <p>
            Review the top 10 candidates for each query.
            Mark visual_relevant as Yes or No in the CSV file.
        </p>

        {''.join(sections)}

    </body>
    </html>
    """

    HTML_PATH.write_text(html, encoding="utf-8")


def prepare_review():

    metadata, clip_embeddings = load_data()

    train_products, test_products = create_product_split(metadata)

    train_mask = metadata["product_id"].isin(train_products).to_numpy()

    index_metadata = metadata.loc[train_mask].reset_index(drop=True)
    index_embeddings = clip_embeddings[train_mask]

    test_metadata = metadata[
        metadata["product_id"].isin(test_products)
    ]

    query_rows = (
        test_metadata
        .sort_values("image_id")
        .drop_duplicates(subset="product_id")
    )

    print("\nProduct split:")
    print("Training products:", len(train_products))
    print("Testing products:", len(test_products))
    print("Index images:", len(index_metadata))
    print("Index products:", index_metadata["product_id"].nunique())
    print("Query products:", len(query_rows))

    # Build CLIP index using training products only
    index = faiss.IndexFlatIP(index_embeddings.shape[1])
    index.add(index_embeddings)

    processor, model = load_dinov2()

    # Precompute DINOv2 features for all dataset images.
    # This avoids repeatedly encoding the same candidate images.
    dinov2_embeddings = generate_dinov2_embeddings(
        metadata,
        processor,
        model
    )

    # Map image IDs to DINOv2 embedding positions
    dino_by_image_id = {
        image_id: embedding
        for image_id, embedding in zip(
            metadata["image_id"],
            dinov2_embeddings
        )
    }

    clip_position_by_image_id = {
        image_id: position
        for position, image_id in enumerate(metadata["image_id"])
    }

    records = []

    for query_number, (_, query_row) in enumerate(
        query_rows.iterrows(),
        start=1
    ):

        query_position = clip_position_by_image_id[
            query_row["image_id"]
        ]

        query_clip_embedding = clip_embeddings[
            query_position
        ].reshape(1, -1)

        scores, indices = index.search(
            query_clip_embedding,
            min(CANDIDATE_K, index.ntotal)
        )

        candidates = index_metadata.iloc[indices[0]].copy()
        candidates["clip_score"] = scores[0]

        # Exclude the query product and keep unique products
        candidates = candidates[
            candidates["product_id"] != query_row["product_id"]
        ]

        candidates = (
            candidates
            .drop_duplicates(subset="product_id", keep="first")
            .head(REVIEW_K)
            .copy()
        )

        if len(candidates) < REVIEW_K:
            raise ValueError(
                f"Only {len(candidates)} candidates found for "
                f"{query_row['product_id']}."
            )

        candidates["clip_rank"] = np.arange(1, len(candidates) + 1)

        query_dino = dino_by_image_id[query_row["image_id"]]

        candidate_dino = np.vstack([
            dino_by_image_id[image_id]
            for image_id in candidates["image_id"]
        ])

        dino_scores = candidate_dino @ query_dino

        candidates["dinov2_score"] = dino_scores

        candidates = candidates.sort_values(
            "dinov2_score",
            ascending=False
        ).reset_index(drop=True)

        candidates["dinov2_rank"] = np.arange(
            1,
            len(candidates) + 1
        )

        candidates["query_product_id"] = query_row["product_id"]
        candidates["query_title"] = query_row["title"]
        candidates["query_category"] = query_row["category"]
        candidates["query_subcategory"] = query_row["subcategory"]
        candidates["query_image_path"] = query_row["image_path"]

        # Leave labels blank for manual human review
        candidates["visual_relevant"] = ""

        records.append(candidates)

        print(
            f"Processed query {query_number}/{len(query_rows)}: "
            f"{query_row['title']}"
        )

    review_df = pd.concat(records, ignore_index=True)

    review_columns = [
        "query_product_id",
        "query_title",
        "query_category",
        "query_subcategory",
        "query_image_path",
        "product_id",
        "title",
        "category",
        "subcategory",
        "image_path",
        "clip_rank",
        "clip_score",
        "dinov2_rank",
        "dinov2_score",
        "visual_relevant"
    ]

    review_df = review_df[review_columns]

    review_df.to_csv(CSV_PATH, index=False)

    generate_html(review_df)

    print("\nDINOv2 visual review prepared!")
    print("Total candidates:", len(review_df))
    print("CSV:", CSV_PATH)
    print("HTML:", HTML_PATH)


if __name__ == "__main__":
    prepare_review()