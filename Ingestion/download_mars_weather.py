import json
import os

import pandas as pd
import requests

from pathlib import Path

# Directory configuration
BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "Data" / "raw" / "csv"

# NASA InSight Weather API
URL = "https://api.nasa.gov/insight_weather/"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    params = {
        "api_key": os.environ.get("NASA_API_KEY", "DEMO_KEY"),
        "feedtype": "json",
        "ver": "1.0"
    }

    print("Requesting Mars weather data...")

    response = requests.get(
        URL,
        params=params,
        timeout=60
    )

    response.raise_for_status()

    data = response.json()

    sol_keys = data.get("sol_keys", [])

    if not sol_keys:
        raise ValueError(
            "No weather observations returned by NASA."
        )

    records = []

    for sol in sol_keys:

        observation = data.get(sol, {})

        temperature = observation.get("AT", {})
        pressure = observation.get("PRE", {})
        wind = observation.get("HWS", {})

        records.append({
            "sol": int(sol),
            "season": observation.get("Season"),
            "first_utc": observation.get("First_UTC"),
            "last_utc": observation.get("Last_UTC"),

            "temperature_avg_c": temperature.get("av"),
            "temperature_min_c": temperature.get("mn"),
            "temperature_max_c": temperature.get("mx"),
            "temperature_samples": temperature.get("ct"),

            "pressure_avg_pa": pressure.get("av"),
            "pressure_min_pa": pressure.get("mn"),
            "pressure_max_pa": pressure.get("mx"),
            "pressure_samples": pressure.get("ct"),

            "wind_avg_ms": wind.get("av"),
            "wind_min_ms": wind.get("mn"),
            "wind_max_ms": wind.get("mx"),
            "wind_samples": wind.get("ct"),

            "source": "NASA InSight Weather API"
        })

    df = pd.DataFrame(records)

    df = df.sort_values("sol")

    # Save structured CSV
    csv_path = OUTPUT_DIR / "mars_weather.csv"

    df.to_csv(csv_path, index=False)

    # Preserve original API response
    json_path = OUTPUT_DIR / "mars_weather_raw.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)

    print("\nDownload successful")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")
    print(f"CSV saved: {csv_path}")
    print(f"JSON saved: {json_path}")

    print("\nDataset preview:")
    print(df.head())

    print("\nMissing values:")
    print(df.isnull().sum())


if __name__ == "__main__":
    main()
