
from pathlib import Path

import numpy as np
import pandas as pd
import faiss


ROOT_DIR = Path(__file__).resolve().parents[2]

METADATA_PATH = ROOT_DIR / "data/processed/image_metadata.csv"
EMBEDDINGS_PATH = ROOT_DIR / "outputs/embeddings/clip_image_embeddings.npy"
IMAGE_IDS_PATH = ROOT_DIR / "outputs/embeddings/image_ids.npy"

OUTPUT_DIR = ROOT_DIR / "outputs/evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_PATH = OUTPUT_DIR / "retrieval_evaluation_results.csv"

TOP_K = 5
CANDIDATE_K = 50
RANDOM_SEED = 42


def load_data():

    metadata = pd.read_csv(METADATA_PATH)
    embeddings = np.load(EMBEDDINGS_PATH).astype(np.float32)
    image_ids = np.load(IMAGE_IDS_PATH)

    # Align metadata with the saved embedding order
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

    # Split products separately within each category
    for category, group in metadata.groupby("category"):

        product_ids = group["product_id"].drop_duplicates().to_numpy(copy=True)

        rng.shuffle(product_ids)

        test_count = max(1, round(len(product_ids) * 0.20))

        test_products.extend(product_ids[:test_count])
        train_products.extend(product_ids[test_count:])

    print("\nProduct split:")
    print("Training products:", len(train_products))
    print("Testing products:", len(test_products))

    return set(train_products), set(test_products)


def calculate_metrics(query_row, retrieved, index_metadata):

    query_category = query_row["category"]
    query_subcategory = query_row["subcategory"]

    retrieved_categories = retrieved["category"].to_numpy()
    retrieved_subcategories = retrieved["subcategory"].to_numpy()

    category_relevant = retrieved_categories == query_category
    subcategory_relevant = retrieved_subcategories == query_subcategory

    # Number of relevant unique products in the index
    category_total = index_metadata.loc[
        index_metadata["category"] == query_category,
        "product_id"
    ].nunique()

    subcategory_total = index_metadata.loc[
        index_metadata["subcategory"] == query_subcategory,
        "product_id"
    ].nunique()

    precision_category = category_relevant.sum() / TOP_K
    precision_subcategory = subcategory_relevant.sum() / TOP_K

    recall_category = (
        category_relevant.sum() / category_total
        if category_total else 0
    )

    recall_subcategory = (
        subcategory_relevant.sum() / subcategory_total
        if subcategory_total else 0
    )

    category_hit = int(category_relevant.any())
    subcategory_hit = int(subcategory_relevant.any())

    # Reciprocal rank of the first matching subcategory
    matching_ranks = np.where(subcategory_relevant)[0]

    reciprocal_rank = (
        1 / (matching_ranks[0] + 1)
        if len(matching_ranks) else 0
    )

    return {
        "precision_category_at_5": precision_category,
        "recall_category_at_5": recall_category,
        "precision_subcategory_at_5": precision_subcategory,
        "recall_subcategory_at_5": recall_subcategory,
        "category_hit_at_5": category_hit,
        "subcategory_hit_at_5": subcategory_hit,
        "mrr_subcategory": reciprocal_rank
    }


def evaluate():

    metadata, embeddings = load_data()

    train_products, test_products = create_product_split(metadata)

    # Build the index using training products only
    train_mask = metadata["product_id"].isin(train_products).to_numpy()

    index_metadata = metadata.loc[train_mask].reset_index(drop=True)
    index_embeddings = embeddings[train_mask]

    # Held-out products become query candidates
    test_metadata = metadata[
        metadata["product_id"].isin(test_products)
    ]

    # One query image per held-out product
    query_rows = (
        test_metadata
        .sort_values("image_id")
        .drop_duplicates(subset="product_id")
    )

    print("\nIndex images:", len(index_metadata))
    print("Index products:", index_metadata["product_id"].nunique())
    print("Query products:", len(query_rows))

    # Build a fresh FAISS index for this evaluation
    index = faiss.IndexFlatIP(index_embeddings.shape[1])
    index.add(index_embeddings)

    evaluation_records = []

    for _, query_row in query_rows.iterrows():

        query_embedding = embeddings[
            metadata.index[metadata["image_id"] == query_row["image_id"]][0]
        ].reshape(1, -1)

        scores, indices = index.search(
            query_embedding,
            min(CANDIDATE_K, index.ntotal)
        )

        # Convert nearest image results into unique product results
        retrieved = index_metadata.iloc[indices[0]].copy()
        retrieved["similarity_score"] = scores[0]

        retrieved = (
            retrieved
            .drop_duplicates(subset="product_id", keep="first")
            .head(TOP_K)
            .reset_index(drop=True)
        )

        # Ensure we have five results for metric calculation
        if len(retrieved) < TOP_K:
            raise ValueError(
                f"Only {len(retrieved)} unique products retrieved "
                f"for query {query_row['product_id']}."
            )

        metrics = calculate_metrics(
            query_row,
            retrieved,
            index_metadata
        )

        record = {
            "query_product_id": query_row["product_id"],
            "query_title": query_row["title"],
            "query_category": query_row["category"],
            "query_subcategory": query_row["subcategory"],
            **metrics,
            "retrieved_product_ids": ", ".join(
                retrieved["product_id"].astype(str)
            ),
            "retrieved_subcategories": ", ".join(
                retrieved["subcategory"].astype(str)
            )
        }

        evaluation_records.append(record)

        print(
            f"Evaluated: {query_row['title']} | "
            f"{query_row['subcategory']} | "
            f"Subcategory P@5: "
            f"{metrics['precision_subcategory_at_5']:.2f}"
        )

    results = pd.DataFrame(evaluation_records)

    results.to_csv(RESULTS_PATH, index=False)

    metric_columns = [
        "precision_category_at_5",
        "recall_category_at_5",
        "precision_subcategory_at_5",
        "recall_subcategory_at_5",
        "category_hit_at_5",
        "subcategory_hit_at_5",
        "mrr_subcategory"
    ]

    summary = results[metric_columns].mean()

    print("\n========== EVALUATION SUMMARY ==========")

    for metric, value in summary.items():
        print(f"{metric}: {value:.4f}")

    print("\nResults saved to:", RESULTS_PATH)


if __name__ == "__main__":
    evaluate()
