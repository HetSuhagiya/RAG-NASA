"""Astra: add page-level section metadata to the three NASA press kit layouts.
Run from Processing/ with Python 3.9+. Uses only the standard library.
"""
import argparse
import json
import re
from pathlib import Path


def contents(pages):
    """Read page 2. Group labels by indentation and pair numbers by height."""
    elements = pages[1]["elements"]
    if not any(e["text"].lower() == "table of contents" for e in elements):
        raise ValueError("Expected a contents page at PDF page 2")
    numbers, labels = [], []
    for e in elements:
        x, y = e["bbox"][:2]
        text = e["text"].strip()
        if text.lower() == "table of contents" or y > pages[1]["page_height"] * .95:
            continue
        if text.isdigit():
            numbers.append((y, int(text)))
            continue
        # A row can contain its own number after the dotted leader.
        parts = re.split(r"\.{2,}", text, maxsplit=1)
        if len(parts) == 2 and parts[1].strip().isdigit():
            numbers.append((y, int(parts[1])))
        labels.append((y, x, parts[0].strip()))

    # Left edges within 5 PDF points belong to the same indentation level.
    margins = []
    for x in sorted(x for _, x, _ in labels):
        if not margins or x - margins[-1] > 5:
            margins.append(x)
    path, starts = [], {}
    for y, x, title in sorted(labels):
        level = min(range(len(margins)), key=lambda i: abs(margins[i] - x))
        if level > len(path):
            raise ValueError(f"Missing parent for {title}")
        path = path[:level] + [title]
        matches = [n for ny, n in numbers if abs(ny - y) <= 4]
        if not matches:  # Parent label, e.g. Mission
            continue
        n = matches[0]
        if len(matches) != 1 or not max(starts, default=2) < n <= len(pages):
            raise ValueError(f"Ambiguous or invalid contents row: {title}")
        starts[n] = path
    if len(starts) != len(numbers) or 3 not in starts:
        raise ValueError("Unmatched contents numbers or missing first section")
    return starts


def normal(text):
    return " ".join(text.lower().replace(":", " ").split())


def enrich(pages):
    starts = contents(pages)
    result = []
    active = []
    for n, page in enumerate(pages, 1):
        if page["page_number"] != n:
            raise ValueError(f"Missing or out-of-order page at {n}")
        lines = page["elements"]
        titles = [e["text"] for e in lines if e["element_type"] == "H1"]
        if n <= 2:
            source = "front_matter"
        elif n in starts:
            active = starts[n]
            source = "contents"
        else:
            source = "inherited"

        # The Perseverance landing kit prints finer spacecraft topics
        # in a distinct 22 pt medium face, absent from its contents.
        if [normal(t) for t in active[:2]] == ["mission", "spacecraft"]:
            medium = [e["text"] for e in lines if e["font"] == "HelveticaNeue-Medium"
                      and e["font_size"] == 22]
            if titles and len(medium) == 2 and normal(medium[0]) == "spacecraft":
                active = active[:2] + [medium[1]]
                source = "page_heading"

        header = " ".join(e["text"] for e in lines
                          if n > 2 and e["bbox"][1] < 25 and not e["text"].isdigit())
        prefixes = [normal(" ".join(active[:i])) for i in range(1, len(active)+1)]
        if not header:
            check = "no_header"
        elif normal(header) == normal(" ".join(active)):
            check = "full_match"
        elif normal(header) in prefixes:
            check = "parent_match"
        else:
            check = "review"

        fields = (active + [None]*3)[:3]
        result.append(dict(page, section_path=active, section=fields[0],
                           subsection=fields[1], topic=fields[2],
                           section_source=source, page_title=" ".join(titles) or None,
                           running_header=header or None, header_check=check))
    return result


def main():
    root = Path(__file__).resolve().parents[1] / "Data" / "processed"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=root / "layout")
    parser.add_argument("--output", type=Path, default=root / "hierarchy")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Choose a separate output folder")
    files = sorted(args.input.glob("*.json"))
    if not files:
        parser.error(f"No layout JSON files in {args.input}")
    args.output.mkdir(parents=True, exist_ok=True)
    for file in files:
        pages = enrich(json.loads(file.read_text(encoding="utf-8")))
        print(f"\n{file.name} ({len(pages)} pages)")
        for p in pages:
            if p["section_source"] in ("contents", "page_heading"):
                print(p["page_number"], " > ".join(p["section_path"]))
            if p["header_check"] == "review":
                print("Check header on page", p["page_number"], p["running_header"])
        (args.output / file.name).write_text(
            json.dumps(pages, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
