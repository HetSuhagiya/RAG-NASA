import pymupdf
import json

from pathlib import Path
from collections import Counter


BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_DIR = BASE_DIR / "Data" / "raw" / "pdf"

OUTPUT_DIR = BASE_DIR / "Data" / "processed" / "layout"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def classify_line(text, size, font, page_number):

    font = font.lower()

    # Cover page
    if page_number == 1:
        return "cover"

    # Visual table of contents
    if page_number == 2:
        return "table_of_contents"

    # Page numbers
    if text == str(page_number) and size <= 10:
        return "page_number"

    # Image attribution
    if text.lower().startswith("image credit"):
        return "image_credit"

    # Captions
    if size <= 9.5 and "italic" in font:
        return "caption"

    # Main heading
    if size >= 35:
        return "H1"

    # Subheading
    if 20 <= size < 35:
        return "H2"

    # Topic heading
    if 14 <= size < 20 and (
        "bold" in font or "condensedb" in font
    ):
        return "H3"

    # Smaller heading candidate
    if 12 <= size < 14 and (
        "bold" in font or "condensedb" in font
    ):
        return "H4"

    return "body"


def extract_line(line):

    spans = [
        span for span in line["spans"]
        if span["text"].strip()
    ]

    if not spans:
        return None

    # Preserve spaces between spans
    text = "".join(
        span["text"] for span in line["spans"]
    ).strip()

    # Identify dominant formatting
    dominant_span = max(
        spans,
        key=lambda span: len(span["text"].strip())
    )

    return {
        "text": text,
        "font": dominant_span["font"],
        "font_size": round(dominant_span["size"], 1),
        "bbox": list(line["bbox"])
    }


pdf_files = sorted(
    file for file in INPUT_DIR.iterdir()
    if file.is_file() and file.suffix.lower() == ".pdf"
)


for pdf_path in pdf_files:

    print("\n" + "=" * 65)
    print(f"DOCUMENT: {pdf_path.name}")
    print("=" * 65)

    document_pages = []
    element_counts = Counter()
    headings = []

    with pymupdf.open(pdf_path) as document:

        for page_number, page in enumerate(document, start=1):

            page_data = page.get_text(
                "dict",
                flags=(
                    pymupdf.TEXTFLAGS_DICT
                    & ~pymupdf.TEXT_PRESERVE_IMAGES
                )
            )

            elements = []

            for block_index, block in enumerate(
                page_data["blocks"]
            ):

                if block["type"] != 0:
                    continue

                for line_index, line in enumerate(block["lines"]):

                    extracted_line = extract_line(line)

                    if extracted_line is None:
                        continue

                    element_type = classify_line(
                        extracted_line["text"],
                        extracted_line["font_size"],
                        extracted_line["font"],
                        page_number
                    )

                    element = {
                        "block_id": block_index,
                        "line_id": line_index,
                        "element_type": element_type,
                        **extracted_line
                    }

                    elements.append(element)

                    element_counts[element_type] += 1

                    if element_type in ["H1", "H2", "H3", "H4"]:

                        headings.append({
                            "page": page_number,
                            "type": element_type,
                            "text": extracted_line["text"]
                        })

            document_pages.append({
                "document_name": pdf_path.name,
                "page_number": page_number,
                "page_width": page.rect.width,
                "page_height": page.rect.height,
                "elements": elements
            })

            # Inspect the visual table of contents
            if page_number == 2:

                print("\nVISUAL TABLE OF CONTENTS")

                for element in elements[:40]:

                    print(
                        f"{element['font_size']} pt | "
                        f"{element['text']}"
                    )

    # Save layout information
    output_path = OUTPUT_DIR / f"{pdf_path.stem}.json"

    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(
            document_pages,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nELEMENT DISTRIBUTION")

    for element_type, count in element_counts.items():
        print(f"{element_type}: {count}")

    print("\nDETECTED HEADING CANDIDATES")

    for heading in headings[:35]:

        print(
            f"Page {heading['page']} | "
            f"{heading['type']} | "
            f"{heading['text']}"
        )

    print(f"\nSaved to: {output_path}")