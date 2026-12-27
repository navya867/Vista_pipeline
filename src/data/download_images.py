
import pandas as pd
import requests
from pathlib import Path
from tqdm import tqdm

MANIFEST_FILE = Path("data/processed/product_manifest.csv")
IMAGE_DIR = Path("data/raw/images")

IMAGE_DIR.mkdir(parents=True, exist_ok=True)


def download_image(url, save_path):
    try:
        response = requests.get(url, timeout=20)
        response.raise_for_status()

        if not response.headers.get("Content-Type", "").startswith("image/"):
            return False

        save_path.write_bytes(response.content)
        return True

    except requests.RequestException as error:
        print(f"\nFailed: {url}")
        print(f"Reason: {error}")
        return False


def main():
    df = pd.read_csv(MANIFEST_FILE)

    successful = 0
    failed = 0

    for index, row in tqdm(df.iterrows(), total=len(df)):
        product_id = row["product_id"]
        image_url = row["image_url"]

        filename = f"{product_id}_{index + 1}.jpg"
        save_path = IMAGE_DIR / filename

        if save_path.exists():
            successful += 1
            continue

        if download_image(image_url, save_path):
            successful += 1
        else:
            failed += 1

    print("\nImage download completed")
    print("Successful:", successful)
    print("Failed:", failed)
    print("Image folder:", IMAGE_DIR)


if __name__ == "__main__":
    main()
