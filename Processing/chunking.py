import json

from pathlib import Path
from statistics import mean, median
from transformers import AutoTokenizer


BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_DIR = BASE_DIR / "Data" / "processed" / "paragraphs"
OUTPUT_DIR = BASE_DIR / "Data" / "processed" / "chunks"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 200

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    use_fast=True
)


def count_tokens(text):

    return len(
        tokenizer.encode(
            text,
            add_special_tokens=False,
            truncation=False,
            verbose=False
        )
    )


def split_long_text(text):

    parts = []

    while count_tokens(text) > CHUNK_SIZE:

        encoded = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
            verbose=False
        )

        offsets = encoded["offset_mapping"]

        end = CHUNK_SIZE

        # Prefer a complete word boundary
        while end > 0:
            position = offsets[end][0]

            if position > 0 and text[position - 1].isspace():
                break

            end -= 1

        if end == 0:
            end = CHUNK_SIZE

        split_position = offsets[end][0]

        part = text[:split_position].strip()

        if not part or count_tokens(part) > CHUNK_SIZE:
            raise ValueError("Unable to split text safely")

        parts.append(part)

        text = text[split_position:].strip()

    if text:
        parts.append(text)

    return parts


def create_chunks(blocks):

    chunks = []
    current_chunk = ""

    for block in blocks:

        text = block["text"].strip()

        if not text:
            continue

        # Split oversized paragraphs when necessary
        parts = (
            split_long_text(text)
            if count_tokens(text) > CHUNK_SIZE
            else [text]
        )

        for part in parts:

            candidate = (
                f"{current_chunk}\n\n{part}"
                if current_chunk
                else part
            )

            if count_tokens(candidate) <= CHUNK_SIZE:

                current_chunk = candidate

            else:

                if current_chunk:
                    chunks.append(current_chunk)

                current_chunk = part

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


all_token_counts = []

json_files = sorted(INPUT_DIR.glob("*.json"))

if not json_files:
    raise FileNotFoundError(f"No JSON files found in {INPUT_DIR}")


for file_path in json_files:

    with open(file_path, encoding="utf-8") as file:
        pages = json.load(file)

    document_chunks = []

    for page in pages:

        chunks = create_chunks(page["blocks"])

        for index, text in enumerate(chunks, start=1):

            token_count = count_tokens(text)

            chunk = {
                "chunk_id": (
                    f"{file_path.stem}"
                    f"_p{page['page_number']}"
                    f"_c{index}"
                ),
                "document_name": page["document_name"],
                "page_number": page["page_number"],
                "section_path": page["section_path"],
                "page_title": page.get("page_title"),
                "text": text,
                "token_count": token_count,
                "chunking_strategy": "paragraph_token",
                "chunk_size": CHUNK_SIZE,
                "overlap": 0
            }

            document_chunks.append(chunk)
            all_token_counts.append(token_count)

    output_path = OUTPUT_DIR / file_path.name

    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(
            document_chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nDocument: {file_path.name}")
    print(f"Chunks generated: {len(document_chunks)}")


if all_token_counts:

    print("\nCHUNKING SUMMARY")

    print(f"Total chunks: {len(all_token_counts)}")
    print(f"Total tokens: {sum(all_token_counts):,}")
    print(f"Average tokens: {mean(all_token_counts):.2f}")
    print(f"Median tokens: {median(all_token_counts)}")
    print(f"Minimum tokens: {min(all_token_counts)}")
    print(f"Maximum tokens: {max(all_token_counts)}")

    print(
        "Chunks below 50 tokens:",
        sum(t < 50 for t in all_token_counts)
    )

    print(
        "Chunks exceeding target:",
        sum(t > CHUNK_SIZE for t in all_token_counts)
    )