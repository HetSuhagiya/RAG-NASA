import pymupdf

from pathlib import Path
from collections import Counter


BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_DIR = BASE_DIR / "Data" / "raw" / "pdf"

pdf_files = sorted(
    file for file in INPUT_DIR.iterdir()
    if file.is_file() and file.suffix.lower() == ".pdf"
)


for pdf_path in pdf_files:

    print("\n" + "=" * 70)
    print(f"DOCUMENT: {pdf_path.name}")
    print("=" * 70)

    with pymupdf.open(pdf_path) as document:

        # Extract table of contents
        toc = document.get_toc()

        print(f"\nTotal pages: {len(document)}")
        print(f"TOC entries: {len(toc)}")

        print("\nTABLE OF CONTENTS")

        for level, title, page_number in toc[:30]:

            print(
                f"Level {level} | "
                f"Page {page_number} | "
                f"{title}"
            )

        # Analyse font distribution
        font_sizes = Counter()
        font_names = Counter()
        font_examples = {}

        for page in document:

            page_data = page.get_text(
                "dict",
                flags=(
                    pymupdf.TEXTFLAGS_DICT
                    & ~pymupdf.TEXT_PRESERVE_IMAGES
                )
            )

            for block in page_data["blocks"]:

                if block["type"] != 0:
                    continue

                for line in block["lines"]:

                    for span in line["spans"]:

                        text = span["text"].strip()

                        if not text:
                            continue

                        size = round(span["size"], 1)
                        font = span["font"]

                        font_sizes[size] += len(text)
                        font_names[font] += len(text)

                        key = (size, font)

                        if key not in font_examples:
                            font_examples[key] = []

                        if len(font_examples[key]) < 3:

                            font_examples[key].append({
                                "page": page.number + 1,
                                "text": text[:100]
                            })

        print("\nFONT SIZE DISTRIBUTION")

        for size, count in font_sizes.most_common(15):

            print(f"{size} pt: {count:,} characters")

        print("\nFONT NAME DISTRIBUTION")

        for font, count in font_names.most_common(10):

            print(f"{font}: {count:,} characters")

        print("\nFONT EXAMPLES")

        for key in sorted(font_examples, reverse=True)[:20]:

            size, font = key

            print(f"\nFont: {font} | Size: {size} pt")

            for example in font_examples[key]:

                print(
                    f"Page {example['page']}: "
                    f"{example['text']}"
                )