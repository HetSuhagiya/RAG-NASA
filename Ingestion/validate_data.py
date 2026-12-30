"""Read-only checks for NASA downloads. Run with .venv/bin/python Ingestion/validate_data.py.
Requires pandas, Pillow and PyMuPDF. CSV record numbers include the header.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MIN_SIZE = 224  # Shortest side in pixels, adjust for the chosen vision encoder.
MISSING = {"", "--", "na", "n/a", "null", "nan", "none", "unknown", "unknown*"}
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp", ".gif"}


def check_duplicates(path, seen, issues):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    original = seen.setdefault(digest.digest(), path)
    if original != path:
        issues.append(f"{path.name} duplicates {original.name}")


def check_images(folder):
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_TYPES)
    issues, seen, referenced = [], {}, set()
    try:
        metadata = pd.read_csv(folder / "image_metadata.csv", dtype=str, keep_default_na=False)
        for column in ("nasa_id", "local_path"):
            if column not in metadata:
                issues.append(f"Missing metadata column: {column}")
                continue
            values = metadata[column].str.strip()
            for value in values[values.duplicated() | values.eq("")]:
                issues.append(f"Duplicate or empty {column}: {value!r}")
        for i, row in metadata.iterrows():
            name = row.get("local_path", "").strip().replace("\\", "/")
            for prefix in ("data/raw/images/", "raw/images/", "images/"):
                if name.lower().startswith(prefix):
                    name = name[len(prefix):]
                    break
            path = folder / name
            if path not in files:
                issues.append(f"Record {i+2}: missing image {name!r}")
            referenced.add(path)
            if row.get("description", "").strip().lower() in MISSING:
                issues.append(f"Record {i+2}: missing description for {name}")
    except (OSError, ValueError, KeyError) as exc:
        issues.append(f"Cannot validate image_metadata.csv: {exc}")

    for path in files:
        if path not in referenced:
            issues.append(f"{path.name}: no metadata")
        try:
            check_duplicates(path, seen, issues)
            with Image.open(path) as image:
                image.load()
                if min(image.size) < MIN_SIZE:
                    issues.append(f"{path.name}: small image {image.width}x{image.height}")
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
            issues.append(f"{path.name}: unreadable image ({exc})")
    return {"files": len(files), "issues": issues}


def check_pdfs(folder):
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() == ".pdf")
    issues, seen = [], {}
    for path in files:
        try:
            check_duplicates(path, seen, issues)
            with pymupdf.open(path) as doc:
                if doc.needs_pass:
                    issues.append(f"{path.name}: password required")
                    continue
                if not doc.is_pdf or doc.is_repaired or not len(doc):
                    issues.append(f"{path.name}: invalid, empty or repaired PDF")
                    continue
                # A majority of image-only pages suggests a scan. No OCR or quality scoring.
                scans = sum(not page.get_text().strip() and bool(page.get_image_info())
                            for page in doc)
                if scans > len(doc) / 2:
                    issues.append(f"{path.name}: likely scanned ({scans}/{len(doc)} pages)")
        except Exception as exc:  # MuPDF can raise several errors while decoding pages.
            issues.append(f"{path.name}: unreadable PDF ({exc})")
    return {"files": len(files), "issues": issues}


# Units as written by the HTML table downloader, including flattened superscripts.
PLANET_UNITS = {
    "Mass": "1024kg", "Diameter": "km", "Density": "kg/m3", "Gravity": "m/s2",
    "Escape Velocity": "km/s", "Rotation Period": "hours", "Length of Day": "hours",
    "Distance from Sun": "106 km", "Perihelion": "106 km", "Aphelion": "106 km",
    "Orbital Period": "days", "Orbital Velocity": "km/s", "Orbital Inclination": "degrees",
    "Obliquity to Orbit": "degrees", "Mean Temperature": "C", "Surface Pressure": "bars",
}


def check_csv(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.index += 2
    issues = {}
    result = {"records": len(df), "issues": issues}
    if df.empty:
        issues["empty CSV"] = True
        return result

    def flag(label, mask):
        rows = df.index[mask.fillna(False)]
        if len(rows):
            issues[label] = {"count": len(rows), "examples": rows[:5].tolist()}

    if path.stem.startswith("planetary_table"):
        # Rows are measurements, columns are planets. Ignore the repeated footer.
        if len(df) > 1 and df.iloc[-1].equals(df.iloc[0]):
            df = df.iloc[:-1]
        if df.iloc[0, 1:].duplicated().any() or df.iloc[0, 1:].eq("").any():
            issues["missing or duplicate planet"] = True
        if len(df) < 2 or len(df.columns) < 2:
            issues["missing planetary measurements"] = True
            return result
        df.columns = ["measurement", *df.iloc[0, 1:]]
        df = df.iloc[1:].set_index("measurement").T
        df.index.name = "planet"
        df = df.reset_index()
        if df.columns.duplicated().any():
            issues["duplicate measurement"] = True
            return result
        result["records"] = len(df)
        result["record_order"] = df.planet.tolist()
        df.index += 1
        for col in df.columns:
            name = col.split(" (")[0]
            if name in PLANET_UNITS and col != f"{name} ({PLANET_UNITS[name]})":
                issues[f"expected {PLANET_UNITS[name]} for {col}"] = True

    df = df.apply(lambda s: s.str.strip())
    missing = df.apply(lambda s: s.str.lower().isin(MISSING))
    result["missing_or_placeholder"] = {k: int(v) for k, v in missing.sum().items() if v}
    df = df.mask(missing)
    flag("duplicate records", df.duplicated())
    numeric = set()
    integers, dates, pairs, ids = [], {}, [], []
    if path.stem == "curiosity_weather":
        ids = ["id", "sol"]
        integers = ["id", "sol", "ls"]
        numeric.update(["pressure", "wind_speed", "abs_humidity"])
        dates = {"terrestrial_date": "%Y-%m-%d", "sunrise": "%H:%M", "sunset": "%H:%M"}
        pairs = [("min_temp", "max_temp"), ("min_gts_temp", "max_gts_temp")]
    elif path.stem == "mars_weather":
        ids = ["sol"]
        integers = ["sol"]
        dates = dict.fromkeys(["first_utc", "last_utc"], "%Y-%m-%dT%H:%M:%SZ")
        pairs = [("first_utc", "last_utc")]
        for field, unit in [("temperature", "c"), ("pressure", "pa"), ("wind", "ms")]:
            integers.append(f"{field}_samples")
            low, avg, high = [f"{field}_{stat}_{unit}" for stat in ("min", "avg", "max")]
            pairs.extend([(low, avg), (avg, high), (low, high)])
    elif path.stem == "exoplanet_composite":
        ids = ["pl_name", "objectid"]
        dates = dict.fromkeys(["disc_pubdate", "pl_pubdate"], "%Y-%m")
        integers = ["disc_year", "sy_pnum", "sy_snum", "sy_mnum"]
        numeric.update(["ra", "dec", "pl_orbper", "pl_orbsmax", "pl_orbeccen",
                        "pl_rade", "pl_radj", "pl_bmasse", "pl_bmassj", "st_teff", "sy_dist"])
        numeric.update(c for c in df if c.endswith(("err1", "err2", "_flag", "lim")))
        numeric.update(c[:-4] for c in df if c.endswith("err1") and c[:-4] in df)
    elif path.stem.startswith("planetary_table"):
        ids = ["planet"]
        integers = ["Number of Moons"]
        for col in df.columns.drop("planet"):
            if col.endswith("?"):
                flag(f"invalid {col}", df[col].notna() & ~df[col].isin(["Yes", "No"]))
            else:
                df[col] = df[col].str.removesuffix("*")
                numeric.add(col)
        pairs = [("Perihelion (106 km)", "Aphelion (106 km)")]
    else:
        issues["unknown schema, only missing values and duplicates checked"] = True

    numeric.update(integers)
    numeric.update(c for pair in pairs for c in pair if c not in dates)
    for col in sorted((numeric | set(ids) | set(dates)) - set(df)):
        issues[f"missing column or incorrect unit: {col}"] = True
    for col in sorted(numeric.intersection(df)):
        value = pd.to_numeric(df[col], errors="coerce")
        flag(f"invalid number: {col}", df[col].notna() & ~np.isfinite(value))
        df[col] = value
        if col in integers:
            flag(f"expected nonnegative integer: {col}", (value < 0) | (value % 1 > 0))
        if col.startswith(("pressure", "wind_", "Surface Pressure")):
            flag(f"negative {col}", value < 0)
        if col.startswith(("temperature_", "min_temp", "max_temp", "min_gts", "max_gts", "Mean Temperature")):
            flag(f"below absolute zero: {col}", value < -273.15)
        if col.split(" (")[0] in PLANET_UNITS:
            if not col.startswith(("Rotation Period", "Mean Temperature")):
                flag(f"negative {col}", value < 0)
        if col in ("pl_orbper", "pl_orbsmax", "pl_rade", "pl_radj", "pl_bmasse", "pl_bmassj", "st_teff", "sy_dist"):
            flag(f"nonpositive {col}", value <= 0)
        if col.endswith("_flag"):
            flag(f"invalid flag: {col}", value.notna() & ~value.isin([0, 1]))
    for col in ids:
        if col in df:
            flag(f"missing ID: {col}", df[col].isna())
            flag(f"duplicate ID: {col}", df[col].notna() & df[col].duplicated())
    for col, fmt in dates.items():
        if col in df:
            parsed = pd.to_datetime(df[col], format=fmt, errors="coerce")
            flag(f"invalid {col} ({fmt})", df[col].notna() & (parsed.dt.strftime(fmt) != df[col]))
            df[col] = parsed
    for low, high in pairs:
        if low in df and high in df:
            flag(f"{low} exceeds {high}", df[low] > df[high])
    for col, low, high in [("ra", 0, 360), ("dec", -90, 90), ("ls", 0, 360),
                           ("pl_orbeccen", 0, 1), ("Orbital Eccentricity", 0, 1)]:
        if col in numeric and col in df:
            flag(f"out of range: {col}", (df[col] < low) | (df[col] > high))
    # Allow rounding and independently reported Earth/Jupiter measurements.
    for earth, jupiter, factor in [("pl_rade", "pl_radj", 11.2), ("pl_bmasse", "pl_bmassj", 318)]:
        if earth in numeric and earth in df and jupiter in df:
            flag(f"check units: {earth}/{jupiter}", (df[earth] - factor * df[jupiter]).abs() > 0.1 * df[earth].abs())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "Data" / "raw")
    args = parser.parse_args()
    raw = args.raw
    if not raw.is_dir():
        parser.error(f"Missing raw data directory: {raw}")
    # Some downloaders use lowercase data on case-sensitive filesystems.
    roots = [raw]
    alternative = ROOT / "data" / "raw"
    if raw == ROOT / "Data" / "raw" and alternative.exists() and not alternative.samefile(raw):
        roots.append(alternative)
    image_dir = next((r / "images" for r in roots if (r / "images").exists()), raw / "images")
    report = {"images": check_images(image_dir), "pdf": check_pdfs(raw / "pdf"), "csv": {}}
    for kind in ("images", "pdf"):
        section = report[kind]
        if not section["files"]:
            section["issues"].append("No files found")
        print(f"{kind}: {section['files']} files, {len(section['issues'])} issues")
    for path in sorted(p for r in roots for p in (r / "csv").glob("*.csv")):
        try:
            result = check_csv(path)
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            result = {"issues": {"unreadable CSV": str(exc)}}
        report["csv"][str(path.relative_to(ROOT)) if len(roots) > 1 else path.name] = result
        missing = sum(result.get("missing_or_placeholder", {}).values())
        print(f"{path.name}: {missing:,} missing/placeholder cells, {len(result['issues'])} other issue types")
    if not report["csv"]:
        print("No CSV files found")
    output = raw.parent / "validation_report.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Report: {output}")


if __name__ == "__main__":
    main()
