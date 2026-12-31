import json

from pathlib import Path
from statistics import mean, median
from transformers import AutoTokenizer


# Directory configuration
BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_DIR = BASE_DIR / "Data" / "processed" / "cleaned"


# Model configuration
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

MAX_TOKENS = 256


# Load tokenizer
print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

special_tokens = tokenizer.num_special_tokens_to_add(
    pair=False
)

available_tokens = MAX_TOKENS - special_tokens


# Demonstrate tokenisation
sample_text = (
    "NASA launched the Perseverance rover "
    "to explore the Martian surface."
)

tokens = tokenizer.tokenize(sample_text)

token_ids = tokenizer.encode(
    sample_text,
    add_special_tokens=False
)

print("\nTOKENISATION EXAMPLE")

print(f"Original text: {sample_text}")
print(f"Words: {len(sample_text.split())}")
print(f"Tokens: {tokens}")
print(f"Token IDs: {token_ids}")
print(f"Token count: {len(tokens)}")

print(f"\nMaximum tokens: {MAX_TOKENS}")
print(f"Special tokens: {special_tokens}")
print(f"Available text tokens: {available_tokens}")


# Overall statistics
all_token_counts = []
total_words = 0


# Process documents
json_files = sorted(INPUT_DIR.glob("*.json"))

for file_path in json_files:

    with open(file_path, "r", encoding="utf-8") as file:
        pages = json.load(file)

    token_counts = []
    word_counts = []

    for page in pages:

        text = page["text"]

        token_ids = tokenizer.encode(
            text,
            add_special_tokens=False,
            truncation=False,
            verbose=False
        )

        token_counts.append(len(token_ids))
        word_counts.append(len(text.split()))

    if not token_counts:
        continue

    all_token_counts.extend(token_counts)
    total_words += sum(word_counts)

    exceeding_pages = sum(
        count > available_tokens
        for count in token_counts
    )

    print("\n" + "=" * 60)
    print(f"Document: {file_path.name}")
    print("=" * 60)

    print(f"Total pages: {len(pages)}")
    print(f"Total words: {sum(word_counts):,}")
    print(f"Total tokens: {sum(token_counts):,}")

    print(f"Average tokens per page: {mean(token_counts):.2f}")
    print(f"Median tokens per page: {median(token_counts)}")
    print(f"Minimum tokens: {min(token_counts)}")
    print(f"Maximum tokens: {max(token_counts)}")

    print(f"Pages exceeding limit: {exceeding_pages}")

    percentage = exceeding_pages / len(pages) * 100

    print(f"Percentage exceeding limit: {percentage:.2f}%")


# Consolidated statistics
if all_token_counts and total_words:

    print("\n" + "=" * 60)
    print("OVERALL TOKEN STATISTICS")
    print("=" * 60)

    total_tokens = sum(all_token_counts)

    print(f"Total pages: {len(all_token_counts)}")
    print(f"Total words: {total_words:,}")
    print(f"Total tokens: {total_tokens:,}")

    print(f"Tokens per word: {total_tokens / total_words:.2f}")

    print(
        f"Average tokens per page: "
        f"{mean(all_token_counts):.2f}"
    )

    print(
        f"Pages exceeding model limit: "
        f"{sum(t > available_tokens for t in all_token_counts)}"
    )