"""Group wrapped lines in Astra's reading-order JSON. Python 3.9+, no installs."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "Data" / "processed"
BULLET = re.compile(r"^(?:[•▪●]|\d+[.)]\s|[-–]\s)")
LIGATURES = str.maketrans({"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl"})


def continues(previous, line):
    """Adjacent body lines in the same column usually belong together."""
    if previous["element_type"] != "body" or line["element_type"] != "body":
        return False
    x, y, _, bottom = previous["bbox"]
    left, top, _, _ = line["bbox"]
    height = bottom - y
    # A sentence may continue from the bottom left to the top right.
    if (left > x + 100 and top < y - 50 and line["text"][:1].islower()
            and previous["text"][-1:].isalnum()):
        return True
    return abs(left - x) <= 15 and 0.45 * height < top - y <= 1.5 * height


def group(lines):
    blocks = []
    previous = None
    for line in lines:
        text = " ".join(line["text"].translate(LIGATURES).split())
        kind = line["element_type"]
        if kind == "body":
            kind = "list_item" if BULLET.match(text) else "paragraph"

        if previous and kind == "paragraph" and continues(previous, line):
            block = blocks[-1]
            # Keep compound words such as five-jointed intact.
            space = "" if re.search(r"\w-$", block["text"]) else " "
            block["text"] += space + text
            block["source_indices"].extend(line["source_indices"])
        else:
            blocks.append(dict(kind=kind, text=text,
                               source_indices=list(line["source_indices"])))
        previous = line

    # Every original line must still be represented, in exactly the same order.
    def indices(items):
        return [i for item in items for i in item["source_indices"]]
    if indices(lines) != indices(blocks):
        raise ValueError("Source lines changed during grouping")
    return blocks


def main():
    files = sorted((ROOT / "reading_order").glob("*.json"))
    if not files:
        raise SystemExit(f"No reading-order JSON in {ROOT / 'reading_order'}")
    output = ROOT / "paragraphs"
    output.mkdir(exist_ok=True)
    for file in files:
        pages = json.loads(file.read_text(encoding="utf-8"))
        results = []
        for page in pages:
            blocks = group(page["reading_order"])
            results.append(dict(document_name=page["document_name"],
                                page_number=page["page_number"],
                                section_path=page["section_path"],
                                page_title=page.get("page_title"), blocks=blocks))
        target = output / file.name
        target.write_text(json.dumps(results, ensure_ascii=False, indent=2),
                          encoding="utf-8")
        print(target, sum(len(p["blocks"]) for p in results), "blocks")


if __name__ == "__main__":
    main()
