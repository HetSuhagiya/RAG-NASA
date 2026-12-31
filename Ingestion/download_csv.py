import requests
import pandas as pd
from io import StringIO
from pathlib import Path

# Define output directory
BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "Data" / "raw" / "csv"

# NASA Exoplanet Archive API
url = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

params = {
    "query": "SELECT * FROM pscomppars",
    "format": "csv"
}


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading exoplanet dataset...")

    response = requests.get(
        url,
        params=params,
        timeout=180
    )

    response.raise_for_status()

    # Convert API response into a DataFrame
    df = pd.read_csv(StringIO(response.text))

    if df.empty or "pl_name" not in df.columns:
        raise ValueError("Invalid or empty dataset received")

    # Save dataset
    output_path = OUTPUT_DIR / "exoplanet_composite.csv"

    df.to_csv(output_path, index=False)

    # Display download summary
    print("Download successful")
    print(f"Rows: {df.shape[0]:,}")
    print(f"Columns: {df.shape[1]:,}")
    print(f"File size: {output_path.stat().st_size / 1024**2:.2f} MB")
    print(f"Saved to: {output_path}")

    print("\nDataset preview:")
    print(df.head())


if __name__ == "__main__":
    main()
