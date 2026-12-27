import pandas as pd

INPUT_PATH = "outputs/evaluation/visual_review.csv"

df = pd.read_csv(INPUT_PATH)

# Convert Yes/No labels into numeric values
df["visual_relevant"] = (
    df["visual_relevant"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map({"yes": 1, "no": 0, "1": 1, "0": 0})
)

if df["visual_relevant"].isna().any():
    raise ValueError("Some visual_relevant labels are missing or invalid.")

# Overall visual precision@5
overall_precision = df["visual_relevant"].mean()

# Precision for each query
per_query = (
    df.groupby(
        ["query_product_id", "query_title", "query_subcategory"]
    )["visual_relevant"]
    .mean()
    .reset_index(name="visual_precision_at_5")
)

# Average precision by query subcategory
per_category = (
    per_query.groupby("query_subcategory")["visual_precision_at_5"]
    .mean()
    .reset_index()
)

print("\nOVERALL VISUAL EVALUATION")
print("-------------------------")
print(f"Total results: {len(df)}")
print(f"Relevant results: {df['visual_relevant'].sum()}")
print(f"Visual Precision@5: {overall_precision:.4f}")

print("\nPRECISION BY SUBCATEGORY")
print(per_category.to_string(index=False))

per_query.to_csv(
    "outputs/evaluation/visual_precision_per_query.csv",
    index=False
)

per_category.to_csv(
    "outputs/evaluation/visual_precision_per_subcategory.csv",
    index=False
)

print("\nEvaluation files saved successfully!")