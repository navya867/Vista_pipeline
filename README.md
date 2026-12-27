# Product Visual RAG

A multimodal product discovery system that retrieves visually similar products, reranks search results, and compares product attributes using computer vision and vision-language models.

## Key Features

- Image-based product retrieval using CLIP embeddings.
- FAISS-powered visual similarity search.
- DINOv2-based candidate reranking.
- Product attribute extraction using Qwen2-VL.
- Automated comparison of product categories, colours, patterns, and visual details.

## Models & Technologies

| Model / Technology | Purpose |
|---|---|
| **CLIP ViT-B/32** | Generates 512-dimensional visual embeddings for product images. |
| **FAISS** | Performs nearest-neighbour similarity search using normalized embeddings. |
| **DINOv2-small** | Extracts visual features to rerank retrieved product candidates. |
| **Qwen2-VL-2B-Instruct** | Extracts product categories, colours, patterns, and visible design attributes from images. |
| **Python, Pandas, NumPy** | Attribute matching, data processing, and evaluation. |

## Workflow

1. Generate image embeddings using CLIP.
2. Retrieve visually similar products using FAISS.
3. Rerank candidate products using DINOv2.
4. Extract visual attributes using Qwen2-VL.
5. Compare product attributes and generate structured reports.

## Evaluation Results

### Visual Retrieval

| Metric | Result |
|---|---:|
| Visual Precision@5 | **90%** |

### CLIP vs DINOv2 Reranking

| Metric | CLIP | DINOv2 |
|---|---:|---:|
| Precision@1 | 95% | 95% |
| Precision@5 | 83% | **85%** |
| Recall@5 | 57.04% | **62.25%** |
| NDCG@5 | 0.8937 | **0.9229** |
| MRR@5 | **0.9750** | 0.9667 |

### Attribute Extraction Validation

| Metric | Colour | Pattern |
|---|---:|---:|
| Micro Precision | 93.5% | 57.7% |
| Micro Recall | 61.7% | 36.6% |
| Micro F1 | **74.4%** | **44.8%** |
| Average Jaccard | 62.5% | 40.8% |


## Future Improvements

- Expand retrieval evaluation across a larger product catalogue.
- Improve fine-grained pattern and texture extraction.
- Extend attribute validation across additional product categories.
- Improve attribute matching for more detailed product comparisons.

