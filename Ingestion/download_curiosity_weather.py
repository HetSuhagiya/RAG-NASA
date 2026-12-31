import requests
import pandas as pd
import json

from pathlib import Path

# Directory configuration
BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "Data" / "raw" / "csv"

# NASA Curiosity weather endpoint
URL = (
    "https://mars.nasa.gov/rss/api/"
    "?feed=weather&category=msl&feedtype=json"
)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading Curiosity weather data...")

    response = requests.get(URL, timeout=120)
    response.raise_for_status()

    data = response.json()

    observations = data.get("soles", [])

    if not observations:
        raise ValueError("No weather observations returned.")

    # Preserve the original API response
    json_path = OUTPUT_DIR / "curiosity_weather_raw.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)

    # Convert observations to CSV
    df = pd.DataFrame(observations)

    csv_path = OUTPUT_DIR / "curiosity_weather.csv"

    df.to_csv(csv_path, index=False)

    # Preserve scientific field descriptions
    metadata_path = OUTPUT_DIR / "curiosity_weather_metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(
            data.get("descriptions", {}),
            file,
            indent=4,
            ensure_ascii=False
        )

    # Download summary
    print("\nDownload successful")
    print(f"Rows: {df.shape[0]:,}")
    print(f"Columns: {df.shape[1]}")
    print(f"Unique sols: {df['sol'].nunique():,}")

    print("\nFiles generated:")

    for path in [csv_path, json_path, metadata_path]:
        print(
            f"{path.name}: "
            f"{path.stat().st_size / 1024:.2f} KB"
        )

    print("\nDataset preview:")
    print(df.head())

    print("\nColumn names:")
    print(df.columns.tolist())


if __name__ == "__main__":
    main()
