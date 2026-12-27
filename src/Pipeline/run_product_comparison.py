
import json
import gc
from pathlib import Path

import torch
import torch.nn.functional as F

from PIL import Image
from transformers import AutoImageProcessor, AutoModel

from src.retrieval.search_similar_products import (
    ProductImageRetriever,
    resolve_image_path
)

from src.generation.two_stage_product_comparator import (
    TwoStageProductComparator,
    generate_report,
    JSON_OUTPUT,
    TEXT_OUTPUT
)


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

QUERY_IMAGE = ROOT_DIR / "data/raw/images/18602872_1.jpg"

DINOV2_MODEL = "facebook/dinov2-small"

DEVICE = "cpu"

CLIP_CANDIDATE_K = 50
DINO_CANDIDATE_K = 10
FINAL_TOP_K = 5


# ============================================================
# HELPER: SAVE JSON
# ============================================================

def save_json(data, output_path):

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
            default=str
        )


# ============================================================
# STAGE 1: CLIP IMAGE RETRIEVAL
# ============================================================

def retrieve_clip_candidates():

    print("\n" + "=" * 60)
    print("STAGE 1: CLIP IMAGE RETRIEVAL")
    print("=" * 60)

    retriever = ProductImageRetriever()

    try:

        results = retriever.search(
            query_image_path=QUERY_IMAGE,
            top_k=DINO_CANDIDATE_K,
            candidate_k=CLIP_CANDIDATE_K
        )

        # The retriever returns a Pandas DataFrame.
        # Convert it into a list of dictionaries.
        results = results.to_dict(
            orient="records"
        )

    finally:

        del retriever
        gc.collect()

    # Prepare candidate records.
    clip_candidates = []

    for rank, product in enumerate(
        results,
        start=1
    ):

        product["clip_rank"] = rank

        # Use the actual score column returned by the retriever.
        product["similarity_score"] = float(
            product["similarity_score"]
        )

        # Resolve image paths before passing them to DINOv2.
        product["image_path"] = str(
            resolve_image_path(product["image_path"])
        )

        clip_candidates.append(product)

    print(
        f"\nCLIP candidates retrieved: "
        f"{len(clip_candidates)}"
    )

    for product in clip_candidates:

        print(
            f"CLIP Rank: {product['clip_rank']} | "
            f"Product ID: {product['product_id']} | "
            f"Similarity: {product['similarity_score']:.4f}"
        )

    return clip_candidates


# ============================================================
# STAGE 2: LOAD DINOV2
# ============================================================

def load_dinov2():

    print("\nLoading DINOv2 model...")

    processor = AutoImageProcessor.from_pretrained(
        DINOV2_MODEL
    )

    model = AutoModel.from_pretrained(
        DINOV2_MODEL
    )

    model.to(DEVICE)
    model.eval()

    print("DINOv2 loaded successfully.")

    return processor, model


# ============================================================
# STAGE 3: DINOV2 IMAGE EMBEDDING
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

        # Extract CLS token embedding.
        embedding = outputs.last_hidden_state[:, 0, :]

        # L2 normalization.
        embedding = F.normalize(
            embedding,
            p=2,
            dim=1
        )

    return embedding.cpu()


# ============================================================
# STAGE 4: DINOV2 RERANKING
# ============================================================

def rerank_with_dinov2(clip_candidates):

    print("\n" + "=" * 60)
    print("STAGE 2: DINOV2 RERANKING")
    print("=" * 60)

    if not clip_candidates:

        print("No CLIP candidates available.")
        return []

    processor, model = load_dinov2()

    try:

        print("\nEncoding query image...")

        query_embedding = encode_dinov2_image(
            QUERY_IMAGE,
            processor,
            model
        )

        reranked_products = []

        for index, product in enumerate(
            clip_candidates,
            start=1
        ):

            print(
                f"Encoding candidate "
                f"{index}/{len(clip_candidates)}..."
            )

            product_embedding = encode_dinov2_image(
                product["image_path"],
                processor,
                model
            )

            # Cosine similarity between normalized embeddings.
            similarity = torch.sum(
                query_embedding * product_embedding,
                dim=1
            ).item()

            product["dinov2_score"] = float(
                similarity
            )

            reranked_products.append(product)

        # Sort by DINOv2 similarity.
        reranked_products.sort(
            key=lambda x: x["dinov2_score"],
            reverse=True
        )

        # Select final top 5 products.
        final_products = reranked_products[:FINAL_TOP_K]

        for rank, product in enumerate(
            final_products,
            start=1
        ):

            product["dinov2_rank"] = rank

        print("\nDINOv2 Top Results:")

        for product in final_products:

            print(
                f"DINOv2 Rank: {product['dinov2_rank']} | "
                f"Product ID: {product['product_id']} | "
                f"Score: {product['dinov2_score']:.4f}"
            )

        return final_products

    finally:

        del model
        del processor

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ============================================================
# STAGE 5: PREPARE RETRIEVED PRODUCTS
# ============================================================

def prepare_retrieved_products(products):

    prepared_products = []

    for product in products:

        prepared_products.append({

            **product,

            # Preserve original CLIP retrieval rank.
            "rank": product["clip_rank"],

            "clip_rank": product["clip_rank"],

            "dinov2_rank": product["dinov2_rank"],

            "clip_score": product["similarity_score"],

            "dinov2_score": product["dinov2_score"]

        })

    return prepared_products


# ============================================================
# STAGE 6: QWEN IMAGE ANALYSIS
# ============================================================

def run_qwen_analysis(retrieved_products):

    print("\n" + "=" * 60)
    print("STAGE 3: QWEN IMAGE ANALYSIS")
    print("=" * 60)

    comparator = TwoStageProductComparator()

    data = {

        "query_image_path": str(QUERY_IMAGE),

        "query_description": "",

        "retrieved_products": []

    }

    try:

        # ----------------------------------------------------
        # Analyze query image
        # ----------------------------------------------------

        print("\nAnalyzing query image...")

        # Updated method accepts only image_path.
        query_description = comparator.analyze_single_image(
            QUERY_IMAGE
        )

        data["query_description"] = query_description

        # Save query analysis.
        save_json(data, JSON_OUTPUT)

        # ----------------------------------------------------
        # Analyze retrieved product images
        # ----------------------------------------------------

        for index, product in enumerate(
            retrieved_products,
            start=1
        ):

            print(
                f"\nAnalyzing retrieved product "
                f"{index}/{len(retrieved_products)}..."
            )

            # Updated method accepts only image_path.
            description = comparator.analyze_single_image(
                product["image_path"]
            )

            product_data = {

                **product,

                "image_path": str(product["image_path"]),

                "description": description

            }

            data["retrieved_products"].append(
                product_data
            )

            # Save progressively after every image.
            save_json(data, JSON_OUTPUT)

        print("\nQwen image analysis completed.")

        return data

    finally:

        comparator.unload()

        gc.collect()


# ============================================================
# STAGE 7: FEATURE-BASED PRODUCT COMPARISON
# ============================================================

def run_feature_comparison(data):

    print("\n" + "=" * 60)
    print("STAGE 4: FEATURE-BASED PRODUCT COMPARISON")
    print("=" * 60)

    print("\nGenerating final comparison...")

    report, comparisons = generate_report(data)

    data["comparisons"] = comparisons

    data["final_report"] = report

    save_json(data, JSON_OUTPUT)

    TEXT_OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        TEXT_OUTPUT,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report)

    print("\nFINAL COMPARISON")
    print("=" * 60)

    print(report)

    print(f"\nJSON saved: {JSON_OUTPUT}")

    print(f"Text report saved: {TEXT_OUTPUT}")

    return data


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

    # --------------------------------------------------------
    # Stage 1: CLIP retrieval
    # --------------------------------------------------------

    clip_candidates = retrieve_clip_candidates()

    if not clip_candidates:

        print("\nNo similar products retrieved.")
        return

    # --------------------------------------------------------
    # Stage 2: DINOv2 reranking
    # --------------------------------------------------------

    final_products = rerank_with_dinov2(
        clip_candidates
    )

    if not final_products:

        print("\nNo products available for analysis.")
        return

    # --------------------------------------------------------
    # Stage 3: Prepare product metadata
    # --------------------------------------------------------

    prepared_products = prepare_retrieved_products(
        final_products
    )

    # --------------------------------------------------------
    # Stage 4: Qwen image analysis
    # --------------------------------------------------------

    data = run_qwen_analysis(
        prepared_products
    )

    # --------------------------------------------------------
    # Stage 5: Feature comparison
    # --------------------------------------------------------

    run_feature_comparison(data)

    print("\n" + "=" * 60)
    print("PRODUCT VISUAL RAG PIPELINE COMPLETED")
    print("=" * 60)


if __name__ == "__main__":

    main()
