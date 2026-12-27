# Product Visual RAG: Visual Product Retrieval and Attribute Comparison

An end-to-end multimodal product discovery pipeline that retrieves visually similar products using computer vision embeddings, improves ranking with a second vision model, and extracts product attributes using a vision-language model.

The system combines **CLIP, FAISS, DINOv2, and Qwen2-VL** to support image-based product discovery and visual attribute comparison.

## Project Overview

Traditional product search often relies on text descriptions, product titles, and manually assigned metadata. However, these details may not fully capture the visual characteristics of a product.

This project explores an image-based retrieval approach where a product image is used as the query. The system retrieves visually relevant products, reranks the candidates, and uses a vision-language model to describe and compare their visible attributes.

### Key Features

- Image-based product retrieval using CLIP embeddings.
- FAISS-based nearest-neighbour similarity search.
- Two-stage retrieval with DINOv2-based candidate reranking.
- Visual attribute extraction using Qwen2-VL.
- Attribute comparison across retrieved products.
- Human-judged visual relevance evaluation.
- Cross-model validation of extracted colours and patterns.

## System Architecture

```text
                 Input Product Image
                         |
                         v
                CLIP Image Encoder
                         |
                         v
                Image Embedding
                         |
                         v
                 FAISS Retrieval
                         |
                         v
              Candidate Product Pool
                         |
                         v
                DINOv2 Reranking
                         |
                         v
                 Top-5 Products
                         |
              +----------+----------+
              |                     |
              v                     v
       Qwen2-VL Analysis      Qwen2-VL Analysis
        Query Product         Retrieved Products
              |                     |
              +----------+----------+
                         |
                         v
               Attribute Comparison
                         |
                         v
                Comparison Report
```

## Models and Technologies

| Component | Technology | Purpose |
|---|---|---|
| Image embeddings | CLIP ViT-B/32 | Generate visual embeddings |
| Vector search | FAISS | Retrieve nearest visual matches |
| Reranking | DINOv2-small | Reorder retrieved candidates |
| Vision-language analysis | Qwen2-VL-2B-Instruct | Extract visible product attributes |
| Similarity comparison | Python | Compare extracted attributes |
| Data processing | Pandas, NumPy | Metadata processing and evaluation |

## Dataset

The project uses the [Product Images dataset](https://github.com/pazhanir/product-images).

Dataset selection:
- 929 products across 12 categories and 86 subcategories.
- 100 selected products across 5 categories.
- 200 intended image records, with 199 successfully downloaded.
- Two images per product were selected where available.

Selected categories:

- Women's Clothing
- Unisex Clothing
- Footwear
- Bags and Wallets
- Home and Living

For retrieval evaluation, products were split at the product level to prevent images belonging to the same product from appearing in both the index and query sets.

## Retrieval Pipeline

### 1. CLIP Embedding Generation

CLIP ViT-B/32 converts product images into 512-dimensional embeddings.

The embeddings are L2-normalized before indexing. This allows inner-product similarity in FAISS to represent cosine similarity.

### 2. FAISS Similarity Search

FAISS uses an `IndexFlatIP` index to retrieve visually similar image candidates.

The retrieval process:
1. Encode the query image.
2. Search the FAISS index for nearest image embeddings.
3. Exclude images belonging to the query product.
4. Deduplicate results by product ID.
5. Return the candidate products.

### 3. DINOv2 Reranking

The initial CLIP candidate pool is reranked using DINOv2-small image embeddings.

This creates a two-stage retrieval process:
- CLIP performs initial candidate retrieval.
- DINOv2 recalculates visual similarity within the candidate pool and reorders the results.

The reranking stage aims to improve the relevance of the final product ranking.

## Visual Attribute Extraction

Qwen2-VL-2B-Instruct independently analyses the query image and retrieved product images.

The model extracts:

- Product category
- Main colours
- Background
- Pattern
- Visible design details

Each image is analysed independently to reduce the risk of one image influencing the description of another.

The extracted attributes are then compared using Python-based feature matching.

The resulting comparison score is a heuristic **Weighted Attribute Overlap Score**, not a calibrated measure of actual visual similarity.

## Evaluation

The project evaluates retrieval, reranking, and attribute extraction separately.

### 1. Human-Judged Visual Retrieval Evaluation

Evaluation setup:
- 20 held-out query products.
- 80 products in the retrieval index.
- 100 retrieved results judged manually.
- Top-5 results evaluated per query.

| Metric | Result |
|---|---:|
| Visual Precision@5 | 90% |

This means 90 out of the 100 retrieved product results were marked visually relevant during manual evaluation.

### 2. CLIP vs DINOv2 Reranking

DINOv2 reranking was evaluated using manually judged relevance labels within the CLIP candidate pool.

| Metric | CLIP | DINOv2 |
|---|---:|---:|
| Precision@1 | 95% | 95% |
| Precision@5 | 83% | 85% |
| Recall@5 | 57.04% | 62.25% |
| NDCG@5 | 0.8937 | 0.9229 |
| MRR@5 | 0.9750 | 0.9667 |

**Observations:**
- Precision@5 improved by 2 percentage points.
- Recall@5 improved by 5.21 percentage points.
- NDCG@5 improved from 0.8937 to 0.9229.
- Precision@1 remained unchanged.
- MRR@5 decreased slightly.

DINOv2 provided a modest improvement in the overall top-5 ranking, although the improvement was not consistent across every query.

Note: Recall@5 is measured within the CLIP top-10 candidate pool, not across the entire product catalogue.

### 3. Visual Attribute Extraction Validation

Qwen2-VL predictions were compared against independently generated Gemini reference labels for 20 footwear images.

The evaluation used normalized colour and pattern labels to account for common naming variations.

**Colour extraction**

| Metric | Result |
|---|---:|
| Micro Precision | 93.5% |
| Micro Recall | 61.7% |
| Micro F1 | 74.4% |
| Average per-image Jaccard | 62.5% |

**Pattern extraction**

| Metric | Result |
|---|---:|
| Micro Precision | 57.7% |
| Micro Recall | 36.6% |
| Micro F1 | 44.8% |
| Average per-image Jaccard | 40.8% |

The colour results show stronger agreement than pattern extraction. Pattern descriptions were more variable, particularly for fine-grained visual details such as mesh, ribbed textures, and decorative elements.

These figures represent cross-model agreement with Gemini-generated labels, not human-verified ground-truth accuracy. The validation set is also relatively small and contains two views per product.

## Key Findings

1. CLIP provided a strong initial retrieval baseline, achieving 90% human-judged Visual Precision@5 in the held-out evaluation.
2. DINOv2 improved Precision@5 and Recall@5 within the evaluated candidate pool.
3. Colour extraction showed stronger cross-model agreement than pattern extraction.
4. Fine-grained pattern and texture extraction remains more challenging than broad colour identification.
5. Retrieval relevance and attribute agreement measure different aspects of the system and should not be treated as interchangeable.

## Project Structure

```text
product_visual_rag/
│
├── data/
│   ├── raw/
│   │   └── images/
│   └── processed/
│       ├── products.csv
│       ├── product_manifest.csv
│       └── image_metadata.csv
│
├── src/
│   ├── embeddings/
│   │   ├── test_clip.py
│   │   └── generate_image_embeddings.py
│   │
│   ├── retrieval/
│   │   ├── build_faiss_index.py
│   │   └── search_similar_products.py
│   │
│   ├── generation/
│   │   ├── test_qwen.py
│   │   ├── compare_products.py
│   │   ├── pairwise_product_comparator.py
│   │   └── two_stage_product_comparator.py
│   │
│   ├── evaluation/
│   │
│   └── pipeline/
│       └── run_product_comparison.py
│
├── outputs/
│   ├── embeddings/
│   ├── indexes/
│   ├── predictions/
│   └── evaluation/
│
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd product_visual_rag
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the dataset

Download the dataset from the linked source and arrange the product images and metadata according to the project structure.

### 5. Run the pipeline

Run the individual scripts in the following order, using the corresponding module paths:

1. Generate CLIP image embeddings.
2. Build the FAISS index.
3. Run image retrieval.
4. Apply DINOv2 reranking.
5. Run Qwen2-VL attribute extraction.
6. Generate the product comparison report.

Refer to the scripts under `src/` for the implementation and execution commands.

## Limitations

- The dataset contains a relatively small selected subset of the original product catalogue.
- Visual relevance judgments were performed manually on a limited held-out sample.
- DINOv2 reranking is limited to the candidates retrieved by CLIP.
- Attribute extraction depends on the vision-language model's interpretation of visible image content.
- Cross-model validation uses Gemini-generated labels rather than independently annotated human ground truth.
- The attribute overlap score is heuristic and should not be interpreted as a calibrated visual similarity score.

## Future Improvements

- Expand human-annotated attribute validation across all product categories.
- Improve fine-grained texture and pattern extraction.
- Evaluate retrieval on a larger product catalogue.
- Explore more robust attribute matching for visually similar products with different product descriptions.

## Acknowledgements

- [Product Images Dataset](https://github.com/pazhanir/product-images)
- [OpenAI CLIP](https://github.com/openai/CLIP)
- [FAISS](https://github.com/facebookresearch/faiss)
- [DINOv2](https://github.com/facebookresearch/dinov2)
- [Qwen2-VL](https://github.com/QwenLM/Qwen2-VL)

---

**Project Focus:** Computer Vision | Multimodal AI | Visual Search | Image Retrieval | Vision-Language Models | Reranking
