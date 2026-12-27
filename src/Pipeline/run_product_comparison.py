
from pathlib import Path
import gc
import json

import numpy as np
import torch
import pandas as pd

from PIL import Image
from transformers import AutoImageProcessor, AutoModel

from src.retrieval.search_similar_products import ProductImageRetriever

from src.generation.two_stage_product_comparator import (
    TwoStageProductComparator,
    generate_report,
    JSON_OUTPUT,
    TEXT_OUTPUT
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

QUERY_IMAGE = (
    ROOT_DIR / "data/raw/images/18602872_1.jpg"
)

DINOV2_MODEL = "facebook/dinov2-small"

DEVICE = "cpu"

CLIP_CANDIDATE_K = 50
DINO_CANDIDATE_K = 10
FINAL_TOP_K = 5


# ============================================================
# HELPER: RESOLVE IMAGE PATH
# ============================================================

def resolve_image_path(image_path):

    path = Path(image_path)

    if path.is_absolute():
        return path

    return ROOT_DIR / path


# ============================================================
# STEP 1: CLIP + FAISS RETRIEVAL
# ============================================================

def retrieve_clip_candidates():

    print("\n" + "=" * 60)
    print("STEP 1: CLIP + FAISS RETRIEVAL")
    print("=" * 60)

    retriever = ProductImageRetriever()

    candidates = retriever.search(
        QUERY_IMAGE,
        top_k=DINO_CANDIDATE_K,
        candidate_k=CLIP_CANDIDATE_K
    )

    if len(candidates) < DINO_CANDIDATE_K:

        raise ValueError(
            f"Expected {DINO_CANDIDATE_K} candidates, "
            f"received {len(candidates)}."
        )

    candidates = candidates.copy()

    candidates["clip_rank"] = np.arange(
        1,
        len(candidates) + 1
    )

    print("\nCLIP candidate results:")

    for _, row in candidates.iterrows():

        print(
            f"CLIP Rank: {row['clip_rank']} | "
            f"{row['title']} | "
            f"{row['subcategory']} | "
            f"Score: {row['similarity_score']:.4f}"
        )

    del retriever
    gc.collect()

    return candidates


# ============================================================
# STEP 2: LOAD DINOV2
# ============================================================

def load_dinov2():

    print("\n" + "=" * 60)
    print("STEP 2: LOADING DINOV2")
    print("=" * 60)

    processor = AutoImageProcessor.from_pretrained(
        DINOV2_MODEL
    )

    model = AutoModel.from_pretrained(
        DINOV2_MODEL
    )

    model.to(DEVICE)
    model.eval()

    print("DINOv2 loaded successfully!")
    print("Model:", DINOV2_MODEL)
    print("Device:", DEVICE)

    return processor, model


# ============================================================
# STEP 3: GENERATE DINOV2 IMAGE EMBEDDING
# ============================================================

def encode_dinov2_image(
    image_path,
    processor,
    model
):

    image_path = resolve_image_path(image_path)

    with Image.open(image_path) as image:

        image = image.convert("RGB")

        inputs = processor(
            images=image,
            return_tensors="pt"
        )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model(**inputs)

        # CLS token represents global image features.
        embedding = outputs.last_hidden_state[:, 0]

        # L2 normalization.
        embedding = torch.nn.functional.normalize(
            embedding,
            p=2,
            dim=1
        )

    return embedding.cpu().numpy().astype(
        np.float32
    )[0]


# ============================================================
# STEP 4: DINOV2 RERANKING
# ============================================================

def rerank_with_dinov2(
    candidates,
    query_image_path
):

    print("\n" + "=" * 60)
    print("STEP 3: DINOV2 RERANKING")
    print("=" * 60)

    processor, model = load_dinov2()

    try:

        print("\nEncoding query image...")

        query_embedding = encode_dinov2_image(
            query_image_path,
            processor,
            model
        )

        candidate_embeddings = []

        print("\nEncoding CLIP candidates...")

        for index, (_, row) in enumerate(
            candidates.iterrows(),
            start=1
        ):

            embedding = encode_dinov2_image(
                row["image_path"],
                processor,
                model
            )

            candidate_embeddings.append(
                embedding
            )

            print(
                f"Processed candidate "
                f"{index}/{len(candidates)}: "
                f"{row['title']}"
            )

        candidate_embeddings = np.vstack(
            candidate_embeddings
        )

        # Cosine similarity because vectors are normalized.
        dino_scores = (
            candidate_embeddings @ query_embedding
        )

        reranked = candidates.copy()

        reranked["dinov2_score"] = dino_scores

        # Preserve original CLIP ordering information.
        reranked = reranked.sort_values(
            "dinov2_score",
            ascending=False
        ).reset_index(drop=True)

        reranked["dinov2_rank"] = np.arange(
            1,
            len(reranked) + 1
        )

        print("\nDINOv2 reranking results:")

        for _, row in reranked.iterrows():

            print(
                f"DINOv2 Rank: {row['dinov2_rank']} | "
                f"CLIP Rank: {row['clip_rank']} | "
                f"{row['title']} | "
                f"Score: {row['dinov2_score']:.4f}"
            )

        final_results = (
            reranked
            .head(FINAL_TOP_K)
            .copy()
            .reset_index(drop=True)
        )

        print("\nFinal top 5 products:")

        for _, row in final_results.iterrows():

            print(
                f"DINOv2 Rank {row['dinov2_rank']}: "
                f"{row['title']}"
            )

        return final_results

    finally:

        del model
        del processor

        gc.collect()

        print("\nDINOv2 model unloaded.")


# ============================================================
# STEP 5: PREPARE QWEN INPUT
# ============================================================

def prepare_retrieved_products(results):

    retrieved_products = []

    for _, row in results.iterrows():

        retrieved_products.append({

            "product_id": str(
                row["product_id"]
            ),

            "title": str(
                row["title"]
            ),

            "category": str(
                row["category"]
            ),

            "subcategory": str(
                row["subcategory"]
            ),

            "similarity_score": float(
                row["similarity_score"]
            ),

            "dinov2_score": float(
                row["dinov2_score"]
            ),

            "clip_rank": int(
                row["clip_rank"]
            ),

            "dinov2_rank": int(
                row["dinov2_rank"]
            ),

            # Preserve CLIP rank for the comparison report.
            "rank": int(
                row["clip_rank"]
            ),

            "image_path": str(
                resolve_image_path(
                    row["image_path"]
                )
            ),

            "description": ""

        })

    return retrieved_products


# ============================================================
# STEP 6: QWEN IMAGE ANALYSIS
# ============================================================

def run_qwen_analysis(retrieved_products):

    print("\n" + "=" * 60)
    print("STEP 4: QWEN2-VL IMAGE ANALYSIS")
    print("=" * 60)

    comparator = TwoStageProductComparator()

    data = {

        "query_image_path": str(
            QUERY_IMAGE.resolve()
        ),

        "query_description": "",

        "retrieved_products": retrieved_products,

        "comparisons": [],

        "final_comparison": ""

    }

    try:

        # ----------------------------------------------------
        # Analyse query image
        # ----------------------------------------------------

        print("\nAnalysing query image...")

        data["query_description"] = (
            comparator.analyze_single_image(
                QUERY_IMAGE,
                "query"
            )
        )

        # Save query description.
        JSON_OUTPUT.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(
            JSON_OUTPUT,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                data,
                file,
                indent=4,
                ensure_ascii=False
            )

        # ----------------------------------------------------
        # Analyse retrieved images independently
        # ----------------------------------------------------

        for index, product in enumerate(
            retrieved_products,
            start=1
        ):

            print(
                f"\nAnalysing retrieved product "
                f"{index}/{len(retrieved_products)}: "
                f"{product['title']}"
            )

            description = (
                comparator.analyze_single_image(
                    product["image_path"],
                    "retrieved"
                )
            )

            product["description"] = description

            # Save progress after every image.
            with open(
                JSON_OUTPUT,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    data,
                    file,
                    indent=4,
                    ensure_ascii=False
                )

        print("\nAll six image analyses completed.")

    finally:

        comparator.unload()

    return data


# ============================================================
# STEP 7: FEATURE-BASED COMPARISON
# ============================================================

def run_feature_comparison(data):

    print("\n" + "=" * 60)
    print("STEP 5: FEATURE-BASED PRODUCT COMPARISON")
    print("=" * 60)

    report, comparisons = generate_report(
        data
    )

    data["comparisons"] = comparisons

    data["final_comparison"] = report

    # --------------------------------------------------------
    # Save complete JSON
    # --------------------------------------------------------

    with open(
        JSON_OUTPUT,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )

    # --------------------------------------------------------
    # Save complete text report
    # --------------------------------------------------------

    with open(
        TEXT_OUTPUT,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report)

    print("\nFINAL COMPARISON")
    print("=" * 60)
    print(report)

    print("\nReports saved successfully.")

    print("JSON:", JSON_OUTPUT)
    print("TXT:", TEXT_OUTPUT)


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    print("\n" + "=" * 60)
    print("PRODUCT VISUAL RAG PIPELINE")
    print("=" * 60)

    if not QUERY_IMAGE.exists():

        raise FileNotFoundError(
            f"Query image not found: {QUERY_IMAGE}"
        )

    # STEP 1: CLIP retrieval
    clip_candidates = retrieve_clip_candidates()

    # STEP 2: DINOv2 reranking
    final_results = rerank_with_dinov2(
        clip_candidates,
        QUERY_IMAGE
    )

    # STEP 3: Prepare Qwen inputs
    retrieved_products = prepare_retrieved_products(
        final_results
    )

    # STEP 4: Qwen individual image analysis
    data = run_qwen_analysis(
        retrieved_products
    )

    # STEP 5: Feature comparison
    run_feature_comparison(data)

    print("\n" + "=" * 60)
    print("PRODUCT VISUAL RAG PIPELINE COMPLETED!")
    print("=" * 60)


if __name__ == "__main__":

    main()
