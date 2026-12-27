
import pandas as pd
from pathlib import Path

# Project paths
INPUT_FILE = Path("data/processed/products.csv")
OUTPUT_FILE = Path("data/processed/product_manifest.csv")

# Categories for the first experiment
SELECTED_CATEGORIES = [
    "WomensClothing",
    "UnisexClothing",
    "Footwear",
    "BagsAndWallets",
    "HomeAndLiving",
]

PRODUCTS_PER_CATEGORY = 20
IMAGES_PER_PRODUCT = 2


def main():
    df = pd.read_csv(INPUT_FILE)

    # Keep only selected categories
    df = df[df["category_group"].isin(SELECTED_CATEGORIES)]

    # Select a maximum of 20 products per category
    df = (
        df.groupby("category_group", group_keys=False)
        .head(PRODUCTS_PER_CATEGORY)
        .copy()
    )

    records = []

    for _, product in df.iterrows():
        image_urls = str(product["github_images"]).split(",")

        for image_url in image_urls[:IMAGES_PER_PRODUCT]:
            if image_url.strip():
                records.append({
                    "product_id": product["product_id"],
                    "title": product["title"],
                    "category": product["category_group"],
                    "subcategory": product["subcategory"],
                    "image_url": image_url.strip(),
                })

    manifest = pd.DataFrame(records)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(OUTPUT_FILE, index=False)

    print("Dataset preparation complete")
    print("Products selected:", df["product_id"].nunique())
    print("Images selected:", len(manifest))
    print("\nCategory distribution:")
    print(df["category_group"].value_counts())
    print("\nManifest saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
