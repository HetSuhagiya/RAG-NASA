import json

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_DIR = BASE_DIR / "Data" / "processed" / "pdf"

json_files = sorted(INPUT_DIR.glob("*.json"))


for file_path in json_files:

    with open(file_path, "r", encoding="utf-8") as file:
        pages = json.load(file)

    print("\n" + "=" * 70)
    print(f"DOCUMENT: {file_path.name}")
    print("=" * 70)

    if not pages:
        continue

    # Identify the page with the most words
    longest_page = max(
        pages,
        key=lambda page: page["word_count"]
    )

    # Identify a typical content page
    typical_page = next(
        (
            page for page in pages
            if 180 <= page["word_count"] <= 250
        ),
        None
    )

    # Identify low-text pages
    low_text_pages = [
        page for page in pages
        if page["word_count"] < 30
    ]

    print("\nLONGEST PAGE")
    print(f"Page: {longest_page['page_number']}")
    print(f"Words: {longest_page['word_count']}")
    print("-" * 50)
    print(longest_page["text"][:1500])

    if typical_page:

        print("\nTYPICAL PAGE")
        print(f"Page: {typical_page['page_number']}")
        print(f"Words: {typical_page['word_count']}")
        print("-" * 50)
        print(typical_page["text"][:1000])

    print("\nLOW-TEXT PAGES")

    for page in low_text_pages:

        print(f"\nPage: {page['page_number']}")
        print("-" * 50)
        print(page["text"])

    print("\nRAW TEXT REPRESENTATION")
    print(repr(longest_page["text"][:500]))