import json

from pathlib import Path
from statistics import mean, median
from transformers import AutoTokenizer


# Directory configuration
BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_DIR = BASE_DIR / "Data" / "processed" / "cleaned"

OUTPUT_DIR = (
    BASE_DIR / "Data" / "processed" / "chunks" / "fixed_200"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Configuration
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 200
MODEL_LIMIT = 256


# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    use_fast=True
)


def create_chunks(text):

    # Tokenise and retrieve character positions
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
        verbose=False
    )

    offsets = encoded["offset_mapping"]

    chunks = []
    start = 0

    while start < len(offsets):

        end = min(start + CHUNK_SIZE, len(offsets))

        # Avoid splitting a word across chunks
        if end < len(offsets):

            original_end = end

            while end > start:

                next_character = offsets[end][0]

                if next_character > 0 and text[next_character - 1].isspace():
                    break

                end -= 1

            if end == start:
                end = original_end

        # Retrieve original character positions
        start_char = offsets[start][0]
        end_char = offsets[end - 1][1]

        # Extract original text
        chunk_text = text[start_char:end_char]

        # Measure actual token count
        token_count = len(
            tokenizer.encode(
                chunk_text,
                add_special_tokens=False,
                verbose=False
            )
        )

        chunks.append({
            "text": chunk_text,
            "token_count": token_count,
            "word_count": len(chunk_text.split()),
            "start_char": start_char,
            "end_char": end_char
        })

        start = end

    return chunks


# Process all documents
json_files = sorted(INPUT_DIR.glob("*.json"))

all_chunk_sizes = []

for file_path in json_files:

    with open(file_path, encoding="utf-8") as file:
        pages = json.load(file)

    document_chunks = []

    for page in pages:

        page_chunks = create_chunks(page["text"])

        for index, chunk in enumerate(page_chunks, start=1):

            chunk_id = (
                f"{file_path.stem}"
                f"_p{page['page_number']}"
                f"_c{index}"
            )

            chunk_record = {
                "chunk_id": chunk_id,
                "document_name": page["document_name"],
                "page_number": page["page_number"],
                "chunk_index": index,
                "chunking_strategy": "fixed_token",
                "target_chunk_size": CHUNK_SIZE,
                "overlap": 0,
                **chunk
            }

            document_chunks.append(chunk_record)

            all_chunk_sizes.append(chunk["token_count"])

    # Save chunks
    output_path = OUTPUT_DIR / file_path.name

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            document_chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 60)
    print(f"Document: {file_path.name}")
    print(f"Original pages: {len(pages)}")
    print(f"Generated chunks: {len(document_chunks)}")


# Overall chunk statistics
if all_chunk_sizes:

    special_tokens = tokenizer.num_special_tokens_to_add(
        pair=False
    )

    oversized_chunks = sum(
        size + special_tokens > MODEL_LIMIT
        for size in all_chunk_sizes
    )

    small_chunks = sum(
        size < 50
        for size in all_chunk_sizes
    )

    print("\n" + "=" * 60)
    print("CHUNKING SUMMARY")
    print("=" * 60)

    print(f"Total chunks: {len(all_chunk_sizes)}")
    print(f"Total tokens: {sum(all_chunk_sizes):,}")
    print(f"Average chunk size: {mean(all_chunk_sizes):.2f}")
    print(f"Median chunk size: {median(all_chunk_sizes)}")
    print(f"Minimum chunk size: {min(all_chunk_sizes)}")
    print(f"Maximum chunk size: {max(all_chunk_sizes)}")
    print(f"Chunks below 50 tokens: {small_chunks}")
    print(f"Chunks exceeding model limit: {oversized_chunks}")