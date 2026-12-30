import json
import re

from pathlib import Path
from collections import Counter
from statistics import mean, median


# Directory configuration
BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_DIR = BASE_DIR / "Data" / "processed" / "pdf"

json_files = sorted(INPUT_DIR.glob("*.json"))


for file_path in json_files:

    with open(file_path, "r", encoding="utf-8") as file:
        pages = json.load(file)

    print("\n" + "=" * 60)
    print(f"Document: {file_path.name}")
    print("=" * 60)

    if not pages:
        print("No pages extracted.")
        continue

    word_counts = []
    empty_pages = []
    low_text_pages = []

    broken_words = []
    excessive_line_breaks = 0
    replacement_characters = 0

    first_lines = []
    last_lines = []
    page_texts = []

    for page in pages:

        text = page["text"]
        page_number = page["page_number"]

        word_count = len(text.split())

        word_counts.append(word_count)

        # Check empty pages
        if word_count == 0:
            empty_pages.append(page_number)

        # Check pages with limited text
        elif word_count < 30:
            low_text_pages.append(page_number)

        # Identify potential broken words
        broken_words.extend(
            re.findall(r"\w+-\n\w+", text)
        )

        # Identify excessive line breaks
        excessive_line_breaks += len(
            re.findall(r"\n{3,}", text)
        )

        # Identify Unicode replacement characters
        replacement_characters += text.count("\ufffd")

        # Identify potential headers and footers
        lines = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]

        if lines:
            first_lines.append(lines[0])
            last_lines.append(lines[-1])
            page_texts.append(text.strip())

    # Identify duplicate non-empty pages
    duplicate_pages = sum(
        count - 1
        for count in Counter(page_texts).values()
        if count > 1
    )

    print("\nDOCUMENT STATISTICS")

    print(f"Total pages: {len(pages)}")
    print(f"Total words: {sum(word_counts):,}")
    print(f"Average words per page: {mean(word_counts):.2f}")
    print(f"Median words per page: {median(word_counts)}")
    print(f"Minimum words: {min(word_counts)}")
    print(f"Maximum words: {max(word_counts)}")

    print("\nEXTRACTION ISSUES")

    print(f"Empty pages: {empty_pages}")
    print(f"Low-text pages: {low_text_pages}")
    print(f"Potential broken words: {len(broken_words)}")
    print(f"Excessive line breaks: {excessive_line_breaks}")
    print(f"Replacement characters: {replacement_characters}")
    print(f"Duplicate pages: {duplicate_pages}")

    print("\nPOTENTIAL HEADERS")

    for line, count in Counter(first_lines).most_common(5):
        if count > 1:
            print(f"{count} occurrences: {line[:100]}")

    print("\nPOTENTIAL FOOTERS")

    for line, count in Counter(last_lines).most_common(5):
        if count > 1:
            print(f"{count} occurrences: {line[:100]}")

    print("\nBROKEN WORD EXAMPLES")
    print(broken_words[:10])