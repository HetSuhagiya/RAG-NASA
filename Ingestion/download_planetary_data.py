import pandas as pd
import requests

from pathlib import Path
from io import StringIO

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "Data" / "raw" / "csv"

URL = (
    "https://nssdc.gsfc.nasa.gov/"
    "planetary/factsheet/"
)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    response = requests.get(URL, timeout=60)
    response.raise_for_status()

    tables = pd.read_html(StringIO(response.text))

    print(f"Tables found: {len(tables)}")

    for i, df in enumerate(tables):

        output_path = OUTPUT_DIR / f"planetary_table_{i+1}.csv"

        df.to_csv(output_path, index=False)

        print(f"\nTable {i+1}")
        print(f"Rows: {df.shape[0]}")
        print(f"Columns: {df.shape[1]}")
        print(f"Saved: {output_path}")
        print(df.head())


if __name__ == "__main__":
    main()
