
import json
import re
import gc
import argparse
from pathlib import Path

import torch
from PIL import Image
from transformers import (
    AutoProcessor,
    Qwen2VLForConditionalGeneration
)

# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"

JSON_OUTPUT = (
    ROOT_DIR / "outputs/predictions/two_stage_comparison.json"
)

TEXT_OUTPUT = (
    ROOT_DIR / "outputs/predictions/two_stage_comparison.txt"
)

DEVICE = "cpu"
IMAGE_SIZE = (336, 336)

# ============================================================
# FEATURE VOCABULARY
# ============================================================

COLOUR_GROUPS = {
    "yellow": ["yellow", "gold", "mustard"],
    "green": ["green", "olive", "lime"],
    "blue": ["blue", "navy", "cyan"],
    "red": ["red", "maroon", "burgundy"],
    "pink": ["pink", "rose"],
    "white": ["white", "cream", "ivory"],
    "black": ["black"],
    "grey": ["grey", "gray", "silver"],
    "brown": ["brown", "beige", "tan"],
    "teal": ["teal", "turquoise", "aqua"],
    "orange": ["orange", "peach"],
    "purple": ["purple", "violet", "lavender"]
}

PATTERN_GROUPS = {
    "floral": [
        "floral", "flower", "flowers", "blossom"
    ],
    "leafy": [
        "leaf", "leaves", "leafy", "foliage"
    ],
    "geometric": [
        "geometric", "triangle", "triangles",
        "square", "squares", "zigzag", "lines"
    ],
    "abstract": [
        "abstract", "irregular", "artistic"
    ],
    "striped": [
        "stripe", "stripes", "striped"
    ],
    "polka_dot": [
        "polka", "dots", "dot"
    ],
    "solid": [
        "solid", "plain"
    ],
    "printed": [
        "printed", "print"
    ]
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def extract_section(description, field):
    """
    Extract a field from the generated image description.
    """

    pattern = rf"{re.escape(field)}\s*:\s*(.*)"

    match = re.search(
        pattern,
        description,
        flags=re.IGNORECASE
    )

    if match:
        return match.group(1).strip()

    return "Unknown"


def normalize_text(text):
    return str(text).lower().strip()


def extract_features(text, groups):
    """
    Identify canonical features from a text description.
    """

    text = normalize_text(text)

    found = set()

    for canonical, keywords in groups.items():

        for keyword in keywords:

            if re.search(
                rf"\b{re.escape(keyword)}\b",
                text
            ):
                found.add(canonical)
                break

    return found


def get_category(description):

    return extract_section(
        description,
        "PRODUCT CATEGORY"
    )


def get_colours(description):

    text = extract_section(
        description,
        "MAIN COLOURS"
    )

    return extract_features(
        text,
        COLOUR_GROUPS
    )


def get_pattern(description):

    text = extract_section(
        description,
        "PATTERN"
    )

    return extract_features(
        text,
        PATTERN_GROUPS
    )


def format_features(features):

    if not features:
        return "Unknown"

    return ", ".join(
        sorted(features)
    )


def calculate_overlap(query_features, product_features):

    if not query_features or not product_features:
        return None

    intersection = query_features.intersection(
        product_features
    )

    union = query_features.union(
        product_features
    )

    return len(intersection) / len(union)


# ============================================================
# STRUCTURED PRODUCT COMPARISON
# ============================================================

def compare_product(query_description, product_description):

    query_category = get_category(
        query_description
    )

    product_category = get_category(
        product_description
    )

    query_colours = get_colours(
        query_description
    )

    product_colours = get_colours(
        product_description
    )

    query_patterns = get_pattern(
        query_description
    )

    product_patterns = get_pattern(
        product_description
    )

    # --------------------------------------------------------
    # CATEGORY MATCH
    # --------------------------------------------------------

    category_match = (
        normalize_text(query_category)
        == normalize_text(product_category)
        and query_category != "Unknown"
    )

    # --------------------------------------------------------
    # COLOUR COMPARISON
    # --------------------------------------------------------

    shared_colours = (
        query_colours.intersection(product_colours)
    )

    different_query_colours = (
        query_colours - product_colours
    )

    different_product_colours = (
        product_colours - query_colours
    )

    colour_overlap = calculate_overlap(
        query_colours,
        product_colours
    )

    # --------------------------------------------------------
    # PATTERN COMPARISON
    # --------------------------------------------------------

    shared_patterns = (
        query_patterns.intersection(product_patterns)
    )

    different_query_patterns = (
        query_patterns - product_patterns
    )

    different_product_patterns = (
        product_patterns - query_patterns
    )

    pattern_overlap = calculate_overlap(
        query_patterns,
        product_patterns
    )

    # --------------------------------------------------------
    # HEURISTIC SIMILARITY SCORE
    # --------------------------------------------------------

    category_score = (
        1.0 if category_match else 0.0
    )

    colour_score = (
        colour_overlap
        if colour_overlap is not None
        else 0.0
    )

    pattern_score = (
        pattern_overlap
        if pattern_overlap is not None
        else 0.0
    )

    final_score = (
        0.20 * category_score
        + 0.40 * colour_score
        + 0.40 * pattern_score
    )

    if final_score >= 0.65:
        similarity = "High"

    elif final_score >= 0.35:
        similarity = "Medium"

    else:
        similarity = "Low"

    return {

        "category_match": category_match,

        "query_category": query_category,

        "retrieved_category": product_category,

        "query_colours": format_features(
            query_colours
        ),

        "retrieved_colours": format_features(
            product_colours
        ),

        "shared_colours": format_features(
            shared_colours
        ),

        "different_query_colours": format_features(
            different_query_colours
        ),

        "different_retrieved_colours": format_features(
            different_product_colours
        ),

        "query_patterns": format_features(
            query_patterns
        ),

        "retrieved_patterns": format_features(
            product_patterns
        ),

        "shared_patterns": format_features(
            shared_patterns
        ),

        "different_query_patterns": format_features(
            different_query_patterns
        ),

        "different_retrieved_patterns": format_features(
            different_product_patterns
        ),

        "category_score": round(
            category_score, 4
        ),

        "colour_score": round(
            colour_score, 4
        ),

        "pattern_score": round(
            pattern_score, 4
        ),

        "feature_overlap_score": round(
            final_score, 4
        ),

        "visual_similarity": similarity
    }


# ============================================================
# REPORT GENERATION
# ============================================================

def generate_report(data):

    query_description = data[
        "query_description"
    ]

    retrieved_products = data[
        "retrieved_products"
    ]

    query_category = get_category(
        query_description
    )

    query_colours = get_colours(
        query_description
    )

    query_patterns = get_pattern(
        query_description
    )

    comparisons = []

    for product in retrieved_products:

        description = product.get(
            "description",
            product.get(
                "visual_description",
                product.get(
                    "image_analysis",
                    ""
                )
            )
        )

        comparison = compare_product(
            query_description,
            description
        )

        result = {
            "product_id": product.get("product_id"),
            "product_title": product.get("title"),
            "original_retrieval_rank": product.get(
                "rank"
            ),
            **comparison
        }

        comparisons.append(result)

    # --------------------------------------------------------
    # RANK BY FEATURE OVERLAP
    # --------------------------------------------------------

    ranked_comparisons = sorted(
        comparisons,
        key=lambda x: x["feature_overlap_score"],
        reverse=True
    )

    for rank, item in enumerate(
        ranked_comparisons,
        start=1
    ):

        item["comparison_rank"] = rank

    # --------------------------------------------------------
    # TEXT REPORT
    # --------------------------------------------------------

    lines = []

    lines.append("=" * 65)
    lines.append("PRODUCT VISUAL COMPARISON REPORT")
    lines.append("=" * 65)

    lines.append("\nQUERY PRODUCT")

    lines.append(
        f"Category: {query_category}"
    )

    lines.append(
        f"Colours: {format_features(query_colours)}"
    )

    lines.append(
        f"Patterns: {format_features(query_patterns)}"
    )

    lines.append(
        "\nRETRIEVED PRODUCT COMPARISON"
    )

    lines.append("-" * 65)

    for item in ranked_comparisons:

        lines.append(
            f"\nComparison Rank: {item['comparison_rank']}"
        )

        lines.append(
            f"Original Retrieval Rank: "
            f"{item['original_retrieval_rank']}"
        )

        lines.append(
            f"Product: {item['product_title']}"
        )

        lines.append(
            f"Product ID: {item['product_id']}"
        )

        lines.append(
            f"Category Match: {item['category_match']}"
        )

        lines.append(
            f"Query Colours: {item['query_colours']}"
        )

        lines.append(
            f"Retrieved Colours: {item['retrieved_colours']}"
        )

        lines.append(
            f"Shared Colours: {item['shared_colours']}"
        )

        lines.append(
            f"Different Query Colours: "
            f"{item['different_query_colours']}"
        )

        lines.append(
            f"Different Retrieved Colours: "
            f"{item['different_retrieved_colours']}"
        )

        lines.append(
            f"Query Patterns: {item['query_patterns']}"
        )

        lines.append(
            f"Retrieved Patterns: {item['retrieved_patterns']}"
        )

        lines.append(
            f"Shared Patterns: {item['shared_patterns']}"
        )

        lines.append(
            f"Different Query Patterns: "
            f"{item['different_query_patterns']}"
        )

        lines.append(
            f"Different Retrieved Patterns: "
            f"{item['different_retrieved_patterns']}"
        )

        lines.append(
            f"Category Score: {item['category_score']}"
        )

        lines.append(
            f"Colour Score: {item['colour_score']}"
        )

        lines.append(
            f"Pattern Score: {item['pattern_score']}"
        )

        lines.append(
            f"Feature Overlap Score: "
            f"{item['feature_overlap_score']}"
        )

        lines.append(
            f"Qualitative Similarity: "
            f"{item['visual_similarity']}"
        )

        lines.append("-" * 65)

    lines.append("\nOVERALL OBSERVATION")

    if ranked_comparisons:

        best = ranked_comparisons[0]

        lines.append(
            f"Highest feature overlap: "
            f"{best['product_title']} "
            f"(score: {best['feature_overlap_score']})"
        )

        lines.append(
            "The comparison ranking is based on "
            "category, colour and pattern overlap "
            "extracted from the individual image descriptions."
        )

        lines.append(
            "These are heuristic text-feature scores, "
            "not independently validated visual similarity scores."
        )

    return "\n".join(lines), comparisons


# ============================================================
# QWEN IMAGE ANALYSER
# ============================================================

class TwoStageProductComparator:

    def __init__(self):

        print("\nLoading Qwen processor...")

        self.processor = AutoProcessor.from_pretrained(
            MODEL_ID
        )

        print("\nLoading Qwen FP16 model...")

        self.model = (
            Qwen2VLForConditionalGeneration.from_pretrained(
                MODEL_ID,
                torch_dtype=torch.float16,
                device_map="cpu",
                low_cpu_mem_usage=True
            )
        )

        self.model.eval()

        print("\nQwen loaded successfully!")
        print("Device: cpu")
        print("Precision:", self.model.dtype)

    def analyze_single_image(
        self,
        image_path,
        image_role="product"
    ):

        image_path = Path(image_path)

        image = Image.open(
            image_path
        ).convert("RGB")

        image.thumbnail(IMAGE_SIZE)

        prompt = """
        Examine only the visible product in this image.

        Describe the product using these exact fields:

        PRODUCT CATEGORY:
        MAIN COLOURS:
        BACKGROUND:
        PATTERN:
        VISIBLE DESIGN DETAILS:

        Instructions:

        1. Identify colours actually visible on the product.
        2. Describe the main printed pattern.
        3. Do not confuse the bed frame or room with the product.
        4. Do not guess material, fabric composition or specifications.
        5. Do not copy information from another image.
        6. If something cannot be identified, write Unknown.
        7. Keep the description concise and factual.
        """

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": image
                    },
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }
        ]

        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = self.processor(
            text=[text],
            images=[image],
            padding=True,
            return_tensors="pt"
        )

        with torch.no_grad():

            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=180,
                do_sample=False
            )

        # Decode only newly generated tokens.
        generated_ids = [
            output[len(input_ids):]
            for input_ids, output in zip(
                inputs.input_ids,
                output_ids
            )
        ]

        response = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True
        )[0]

        return response.strip()

    def unload(self):

        del self.model
        del self.processor

        gc.collect()

        print("\nQwen model unloaded.")


# ============================================================
# STAGE 2: USE SAVED DESCRIPTIONS
# ============================================================

def run_stage2_only():

    print("\nLoaded saved image descriptions.")

    if not JSON_OUTPUT.exists():

        raise FileNotFoundError(
            f"Saved JSON not found: {JSON_OUTPUT}"
        )

    with open(
        JSON_OUTPUT,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    print(
        "Retrieved products:",
        len(data["retrieved_products"])
    )

    report, comparisons = generate_report(
        data
    )

    data["comparisons"] = comparisons

    data["final_comparison"] = report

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

    with open(
        TEXT_OUTPUT,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report)

    print("\nFINAL COMPARISON")
    print("=" * 65)
    print(report)

    print("\nUpdated reports successfully.")

    print("\nNo Qwen model loading was required.")


# ============================================================
# FULL TWO-STAGE PIPELINE
# ============================================================

def run_full_pipeline():

    if not JSON_OUTPUT.exists():

        raise FileNotFoundError(
            "Saved JSON file is required. "
            "Run your existing pipeline with image paths first."
        )

    with open(
        JSON_OUTPUT,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    comparator = TwoStageProductComparator()

    try:

        query_path = data["query_image_path"]

        print("\nAnalysing query image...")

        query_description = (
            comparator.analyze_single_image(
                query_path,
                "query"
            )
        )

        data["query_description"] = (
            query_description
        )

        for product in data["retrieved_products"]:

            image_path = product["image_path"]

            print(
                "\nAnalysing product:",
                product.get("title")
            )

            description = (
                comparator.analyze_single_image(
                    image_path,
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

        report, comparisons = generate_report(
            data
        )

        data["comparisons"] = comparisons

        data["final_comparison"] = report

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

        with open(
            TEXT_OUTPUT,
            "w",
            encoding="utf-8"
        ) as file:

            file.write(report)

        print("\nFINAL COMPARISON")
        print("=" * 65)
        print(report)

        print("\nReports saved successfully.")

    finally:

        comparator.unload()


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage2-only",
        action="store_true",
        help="Compare previously saved image descriptions."
    )

    args = parser.parse_args()

    if args.stage2_only:

        run_stage2_only()

    else:

        run_full_pipeline()
