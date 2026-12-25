# VISTA – A computer vision pipeline combining visual embeddings, unsupervised clustering and zero-shot attribute prediction.

A modular computer vision pipeline for unsupervised furniture image discovery, visual clustering, and zero-shot colour and material prediction.



## Pipeline

1. `extract.py` prepares and validates image data and metadata.
2. `embed.py` extracts frozen DINOv2-base visual embeddings.
3. `cluster.py` applies PCA, UMAP and HDBSCAN for unsupervised visual clustering.
4. `attributes.py` uses CLIP zero-shot similarity for furniture-type routing and colour and material prediction.
5. `evaluate.py` evaluates clustering and attribute-prediction results.
6. `pipeline.py` orchestrates the complete workflow and generates evaluation outputs.

## Setup

Python 3.12 was used for the local implementation.

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Run

Run the complete pipeline from the project root:

```bash
python -m src.pipeline
```

Optional execution flags:

```bash
# Skip HDBSCAN
python -m src.pipeline --skip-hdbscan

# Skip CLIP attribute prediction
python -m src.pipeline --skip-clip

# Skip evaluation
python -m src.pipeline --skip-evaluation
```

The pipeline expects the prepared dataset and required metadata files to be available in the configured project directories.

## Output Schema

### 1. Clustering Output

| **Column** | **Description** |
|---|---|
| `image_id` | Unique image identifier |
| `cluster_id` | Cluster assigned by HDBSCAN; `-1` indicates noise |
| `type` | Furniture category associated with the image |
| `style` | Dataset-provided style annotation |
| `color` | Dataset-provided colour annotation |
| `material` | Dataset-provided material annotation |

### 2. Attribute Prediction Output

| **Column** | **Description** |
|---|---|
| `image_id` | Unique image identifier |
| `actual_type` | Reference furniture category |
| `predicted_type` | Furniture category predicted by CLIP |
| `type_similarity` | Cosine similarity score for the predicted category |
| `actual_color` | Reference colour annotation |
| `predicted_color` | Top-ranked predicted colour |
| `color_similarity` | Cosine similarity score for the predicted colour |
| `color_top3` | Top three predicted colour candidates with similarity scores |
| `actual_material` | Reference material annotation |
| `predicted_material` | Top-ranked predicted material |
| `material_similarity` | Cosine similarity score for the predicted material |
| `material_top3` | Top three predicted material candidates with similarity scores |

**Note:** CLIP similarity scores represent image-text similarity, not calibrated confidence probabilities.

The 2-D UMAP representation is used for visualization. HDBSCAN clustering is performed in the 10-dimensional UMAP representation after PCA.

## Notes and limitations

- HDBSCAN discovers visual groups based on embedding similarity. Clusters do not necessarily correspond to furniture categories.
- CLIP uses zero-shot cosine similarity to rank candidate labels. Similarity scores are not calibrated confidence probabilities.
- Furniture type prediction is used internally to route colour and material candidate selection.
- Candidate labels are derived from the training annotations.
