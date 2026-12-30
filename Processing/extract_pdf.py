import pymupdf
import json

from pathlib import Path


# Directory configuration
BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_DIR = BASE_DIR / "Data" / "raw" / "pdf"
OUTPUT_DIR = BASE_DIR / "Data" / "processed" / "pdf"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Identify PDF files
pdf_files = sorted(
    file for file in INPUT_DIR.iterdir()
    if file.is_file() and file.suffix.lower() == ".pdf"
)

print(f"Total PDFs found: {len(pdf_files)}")


# Extract text from each PDF
for pdf_path in pdf_files:

    print(f"\nProcessing: {pdf_path.name}")

    pages = []

    with pymupdf.open(pdf_path) as document:

        for page_number, page in enumerate(document, start=1):

            text = page.get_text("text")

            pages.append({
                "document_name": pdf_path.name,
                "page_number": page_number,
                "text": text,
                "word_count": len(text.split()),
                "character_count": len(text)
            })

    # Save extracted text
    output_path = OUTPUT_DIR / f"{pdf_path.stem}.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(pages, file, indent=4, ensure_ascii=False)

    # Extraction summary
    total_words = sum(page["word_count"] for page in pages)

    empty_pages = sum(
        1 for page in pages
        if page["word_count"] == 0
    )

    print(f"Total pages: {len(pages)}")
    print(f"Total words: {total_words:,}")
    print(f"Empty pages: {empty_pages}")
    print(f"Saved to: {output_path}")

print("\nExtraction completed.")