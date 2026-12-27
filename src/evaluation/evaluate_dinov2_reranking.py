
from pathlib import Path

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    ROOT_DIR
    / "outputs/evaluation/dinov2_visual_review.csv"
)

OUTPUT_DIR = ROOT_DIR / "outputs/evaluation"

PER_QUERY_PATH = OUTPUT_DIR / "dinov2_comparison_per_query.csv"
SUMMARY_PATH = OUTPUT_DIR / "dinov2_comparison_summary.csv"
SUBCATEGORY_PATH = OUTPUT_DIR / "dinov2_comparison_by_subcategory.csv"

TOP_K = 5


def parse_relevance(value):

    if pd.isna(value):
        return np.nan

    value = str(value).strip().lower()

    if value in ("true", "yes", "1"):
        return 1

    if value in ("false", "no", "0"):
        return 0

    raise ValueError(f"Invalid relevance label: {value}")


def calculate_ranking_metrics(group, rank_column):

    ranked = group.sort_values(rank_column).reset_index(drop=True)

    top_results = ranked.head(TOP_K)
    relevance = top_results["relevant"].to_numpy()

    precision_at_5 = relevance.sum() / TOP_K

    precision_at_1 = relevance[0]

    # NDCG@5
    discounts = np.log2(np.arange(2, TOP_K + 2))

    dcg = np.sum(relevance / discounts)

    all_relevance = ranked["relevant"].to_numpy()

    ideal_relevance = np.sort(all_relevance)[::-1][:TOP_K]

    ideal_dcg = np.sum(ideal_relevance / discounts)

    ndcg_at_5 = dcg / ideal_dcg if ideal_dcg > 0 else 0

    # MRR@5
    relevant_positions = np.where(relevance == 1)[0]

    mrr_at_5 = (
        1 / (relevant_positions[0] + 1)
        if len(relevant_positions) > 0
        else 0
    )

    # Recall@5 within the judged top-10 candidate pool
    total_relevant = all_relevance.sum()

    recall_at_5 = (
        relevance.sum() / total_relevant
        if total_relevant > 0
        else 0
    )

    return {
        "precision_at_1": precision_at_1,
        "precision_at_5": precision_at_5,
        "recall_at_5": recall_at_5,
        "ndcg_at_5": ndcg_at_5,
        "mrr_at_5": mrr_at_5
    }


def evaluate():

    df = pd.read_csv(INPUT_PATH)

    required_columns = [
        "query_product_id",
        "query_subcategory",
        "clip_rank",
        "dinov2_rank",
        "visual_relevant"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["relevant"] = df["visual_relevant"].apply(
        parse_relevance
    )

    if df["relevant"].isna().any():
        raise ValueError(
            "Some visual_relevant labels are empty. "
            "Complete all labels before evaluation."
        )

    df["relevant"] = df["relevant"].astype(int)

    if df.duplicated(
        subset=["query_product_id", "product_id"]
    ).any():
        raise ValueError("Duplicate query-product candidates found.")

    if not df.groupby("query_product_id").size().eq(10).all():
        raise ValueError(
            "Every query must have exactly 10 judged candidates."
        )

    records = []

    for query_id, group in df.groupby(
        "query_product_id",
        sort=False
    ):

        clip_metrics = calculate_ranking_metrics(
            group,
            "clip_rank"
        )

        dino_metrics = calculate_ranking_metrics(
            group,
            "dinov2_rank"
        )

        record = {
            "query_product_id": query_id,
            "query_subcategory": group.iloc[0]["query_subcategory"]
        }

        for metric, value in clip_metrics.items():
            record[f"clip_{metric}"] = value

        for metric, value in dino_metrics.items():
            record[f"dinov2_{metric}"] = value

        records.append(record)

    results = pd.DataFrame(records)

    results.to_csv(PER_QUERY_PATH, index=False)

    metric_names = [
        "precision_at_1",
        "precision_at_5",
        "recall_at_5",
        "ndcg_at_5",
        "mrr_at_5"
    ]

    summary_records = []

    for metric in metric_names:

        clip_value = results[f"clip_{metric}"].mean()
        dino_value = results[f"dinov2_{metric}"].mean()

        summary_records.append({
            "metric": metric,
            "clip": clip_value,
            "dinov2": dino_value,
            "difference": dino_value - clip_value
        })

    summary = pd.DataFrame(summary_records)

    summary.to_csv(SUMMARY_PATH, index=False)

    # Performance by query subcategory
    subcategory_records = []

    for subcategory, group in results.groupby(
        "query_subcategory"
    ):

        record = {
            "subcategory": subcategory,
            "query_count": len(group)
        }

        for metric in metric_names:

            record[f"clip_{metric}"] = (
                group[f"clip_{metric}"].mean()
            )

            record[f"dinov2_{metric}"] = (
                group[f"dinov2_{metric}"].mean()
            )

        subcategory_records.append(record)

    subcategory_results = pd.DataFrame(
        subcategory_records
    )

    subcategory_results.to_csv(
        SUBCATEGORY_PATH,
        index=False
    )

    print("\n========== OVERALL COMPARISON ==========\n")

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n========== SUBCATEGORY COMPARISON ==========\n")

    print(
        subcategory_results.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n========== RESULTS ==========")
    print("Queries evaluated:", len(results))
    print("Candidate judgments:", len(df))
    print("Relevant candidates:", df["relevant"].sum())

    print("\nFiles saved:")
    print(PER_QUERY_PATH)
    print(SUMMARY_PATH)
    print(SUBCATEGORY_PATH)


if __name__ == "__main__":
    evaluate()
