import json
import re

from pathlib import Path


# Directory configuration
BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_DIR = BASE_DIR / "Data" / "processed" / "pdf"
OUTPUT_DIR = BASE_DIR / "Data" / "processed" / "cleaned"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def clean_text(text, page_number):

    # 1. Normalise line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # 2. Replace common Unicode ligatures
    ligatures = {
        "ﬁ": "fi",
        "ﬂ": "fl",
        "ﬀ": "ff",
        "ﬃ": "ffi",
        "ﬄ": "ffl"
    }

    for original, replacement in ligatures.items():
        text = text.replace(original, replacement)

    # 3. Remove standalone page number at the beginning
    text = re.sub(
        rf"^\s*{page_number}[ \t]*\n",
        "",
        text,
        count=1
    )

    # 4. Repair hyphenated line breaks
    text = re.sub(
        r"(?<=\w)-[ \t]*\n[ \t]*(?=\w)",
        "-",
        text
    )

    # 5. Normalise horizontal whitespace
    text = re.sub(r"[ \t]+", " ", text)

    # 6. Remove spaces around line breaks
    text = re.sub(r" *\n *", "\n", text)

    # 7. Join likely sentence continuations
    text = re.sub(
        r"(?<=[a-z,])\n(?=[a-z])",
        " ",
        text
    )

    # 8. Limit consecutive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # 9. Remove leading and trailing whitespace
    return text.strip()


# Find extracted JSON files
json_files = sorted(INPUT_DIR.glob("*.json"))

total_original_words = 0
total_cleaned_words = 0

for file_path in json_files:

    print(f"\nProcessing: {file_path.name}")

    with open(file_path, "r", encoding="utf-8") as file:
        pages = json.load(file)

    cleaned_pages = []

    for page in pages:

        original_text = page["text"]

        cleaned_text = clean_text(
            original_text,
            page["page_number"]
        )

        cleaned_page = {
            **page,
            "text": cleaned_text,
            "word_count": len(cleaned_text.split()),
            "character_count": len(cleaned_text)
        }

        cleaned_pages.append(cleaned_page)

    # Calculate statistics
    original_words = sum(
        len(page["text"].split())
        for page in pages
    )

    cleaned_words = sum(
        page["word_count"]
        for page in cleaned_pages
    )

    total_original_words += original_words
    total_cleaned_words += cleaned_words

    # Save cleaned document
    output_path = OUTPUT_DIR / file_path.name

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            cleaned_pages,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"Pages processed: {len(cleaned_pages)}")
    print(f"Original words: {original_words:,}")
    print(f"Cleaned words: {cleaned_words:,}")
    print(f"Word difference: {original_words - cleaned_words:,}")

    # Display before and after example
    if pages:

        index = max(
            range(len(pages)),
            key=lambda i: pages[i]["word_count"]
        )

        print("\nBEFORE CLEANING")
        print(repr(pages[index]["text"][:600]))

        print("\nAFTER CLEANING")
        print(repr(cleaned_pages[index]["text"][:600]))


print("\n" + "=" * 60)
print("CLEANING SUMMARY")
print("=" * 60)

print(f"Total original words: {total_original_words:,}")
print(f"Total cleaned words: {total_cleaned_words:,}")