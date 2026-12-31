import requests
import pandas as pd
import time

from pathlib import Path
from PIL import Image
from io import BytesIO

# Directory configuration
BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "Data" / "raw" / "images"

# NASA API configuration
API_URL = "https://images-api.nasa.gov/search"

SEARCH_QUERIES = [
    "Mars geology",
    "Jezero Crater",
    "Mars scientific instruments",
    "Mars rover missions",
    "Mars surface terrain"
]

IMAGES_PER_QUERY = 20


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    metadata = []
    downloaded_ids = set()

    session = requests.Session()

    for query in SEARCH_QUERIES:

        print(f"\nSearching: {query}")

        params = {
            "q": query,
            "media_type": "image",
            "page_size": 100
        }

        response = session.get(
            API_URL,
            params=params,
            timeout=60
        )

        response.raise_for_status()

        items = response.json()["collection"]["items"]

        downloaded = 0

        for item in items:

            if downloaded >= IMAGES_PER_QUERY:
                break

            try:
                data = item["data"][0]
                nasa_id = data["nasa_id"]

                # Prevent duplicate images
                if nasa_id in downloaded_ids:
                    continue

                links = item.get("links", [])

                image_url = next(
                    (
                        link["href"]
                        for link in links
                        if link.get("rel") == "preview"
                    ),
                    None
                )

                if not image_url:
                    continue

                image_response = session.get(
                    image_url,
                    timeout=60
                )

                image_response.raise_for_status()

                # Validate the image
                image = Image.open(
                    BytesIO(image_response.content)
                ).convert("RGB")

                safe_id = "".join(
                    c if c.isalnum() or c in "-_" else "_"
                    for c in nasa_id
                )

                filename = f"{safe_id}.jpg"
                filepath = OUTPUT_DIR / filename

                image.save(filepath, format="JPEG", quality=95)

                # Preserve original metadata
                metadata.append({
                    "nasa_id": nasa_id,
                    "title": data.get("title"),
                    "description": data.get("description"),
                    "date_created": data.get("date_created"),
                    "center": data.get("center"),
                    "keywords": "|".join(
                        data.get("keywords") or []
                    ),
                    "photographer": data.get("photographer"),
                    "search_query": query,
                    "image_url": image_url,
                    "asset_manifest_url": item.get("href"),
                    "local_path": filepath.relative_to(BASE_DIR).as_posix(),
                    "width": image.width,
                    "height": image.height
                })

                downloaded_ids.add(nasa_id)
                downloaded += 1

                print(
                    f"[{downloaded}/{IMAGES_PER_QUERY}] "
                    f"{filename}"
                )

                time.sleep(0.5)

            except Exception as error:
                print(f"Failed to download image: {error}")

        print(f"Category total: {downloaded}")

        # Save progress after each category
        pd.DataFrame(metadata).to_csv(
            OUTPUT_DIR / "image_metadata.csv",
            index=False
        )

    print("\nDownload complete")
    print(f"Total images: {len(metadata)}")
    print(f"Metadata records: {len(metadata)}")
    print(f"Saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
