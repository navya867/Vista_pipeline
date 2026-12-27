
import pandas as pd
from pathlib import Path

MANIFEST_FILE = Path("data/processed/product_manifest.csv")
IMAGE_DIR = Path("data/raw/images")

OUTPUT_FILE = Path("data/processed/image_metadata.csv")


def main():
    df = pd.read_csv(MANIFEST_FILE)

    records = []

    for index, row in df.iterrows():

        filename = f"{row['product_id']}_{index + 1}.jpg"
        image_path = IMAGE_DIR / filename

        # Include only images that actually exist
        if not image_path.exists():
            continue

        records.append({
            "image_id": len(records),
            "filename": filename,
            "image_path": str(image_path),
            "product_id": row["product_id"],
            "title": row["title"],
            "category": row["category"],
            "subcategory": row["subcategory"],
            "image_url": row["image_url"],
        })

    metadata = pd.DataFrame(records)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(OUTPUT_FILE, index=False)

    print("Metadata mapping created")
    print("Total valid image records:", len(metadata))
    print("\nCategory distribution:")
    print(metadata["category"].value_counts())
    print("\nSaved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
