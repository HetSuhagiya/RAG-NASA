import json
import re

from pathlib import Path
from difflib import SequenceMatcher


BASE_DIR = Path(__file__).resolve().parents[1]

ORIGINAL_DIR = BASE_DIR / "Data" / "processed" / "pdf"
CLEANED_DIR = BASE_DIR / "Data" / "processed" / "cleaned"


def normalise_for_comparison(text, page_number):

    ligatures = {
        "ﬁ": "fi",
        "ﬂ": "fl",
        "ﬀ": "ff",
        "ﬃ": "ffi",
        "ﬄ": "ffl"
    }

    for original, replacement in ligatures.items():
        text = text.replace(original, replacement)

    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Account for expected page number removal
    text = re.sub(
        rf"^\s*{page_number}[ \t]*\n",
        "",
        text,
        count=1
    )

    # Account for expected hyphenation repairs
    text = re.sub(
        r"(?<=\w)-[ \t]*\n[ \t]*(?=\w)",
        "-",
        text
    )

    return text.split()


for original_path in sorted(ORIGINAL_DIR.glob("*.json")):

    cleaned_path = CLEANED_DIR / original_path.name

    print("\n" + "=" * 60)
    print(f"Document: {original_path.name}")
    print("=" * 60)

    if not cleaned_path.exists():
        print("ERROR: Cleaned file missing")
        continue

    with open(original_path, encoding="utf-8") as file:
        original_pages = json.load(file)

    with open(cleaned_path, encoding="utf-8") as file:
        cleaned_pages = json.load(file)

    original_ids = [
        page["page_number"] for page in original_pages
    ]

    cleaned_ids = [
        page["page_number"] for page in cleaned_pages
    ]

    if original_ids != cleaned_ids:
        print("ERROR: Page numbers or ordering changed")
        continue

    affected_pages = 0
    unexpected_changes = 0

    for original, cleaned in zip(original_pages, cleaned_pages):

        page_number = original["page_number"]

        original_words = normalise_for_comparison(
            original["text"],
            page_number
        )

        cleaned_words = cleaned["text"].split()

        if original_words == cleaned_words:
            continue

        affected_pages += 1

        matcher = SequenceMatcher(
            None,
            original_words,
            cleaned_words,
            autojunk=False
        )

        for tag, i1, i2, j1, j2 in matcher.get_opcodes():

            if tag == "equal":
                continue

            unexpected_changes += 1

            if unexpected_changes <= 15:

                print(f"\nPage: {page_number}")
                print(f"Change type: {tag}")

                print(
                    "Original:",
                    original_words[i1:i2]
                )

                print(
                    "Cleaned:",
                    cleaned_words[j1:j2]
                )

    print("\nVALIDATION SUMMARY")

    print(f"Total pages: {len(original_pages)}")
    print(f"Affected pages: {affected_pages}")
    print(f"Unexpected changes: {unexpected_changes}")