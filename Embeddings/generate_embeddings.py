import json
import time
import torch
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer


# ============================================================
# 1. DIRECTORY CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_DIR = BASE_DIR / "Data" / "processed" / "chunks"

OUTPUT_DIR = (
    BASE_DIR / "Data" / "processed" / "embeddings"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. MODEL CONFIGURATION
# ============================================================

MODEL_NAME = "BAAI/bge-large-en-v1.5"

BATCH_SIZE = 16

NORMALIZE_EMBEDDINGS = True


# ============================================================
# 3. HARDWARE DETECTION
# ============================================================

if torch.backends.mps.is_available():
    device = "mps"

elif torch.cuda.is_available():
    device = "cuda"

else:
    device = "cpu"


print("=" * 60)
print("HARDWARE INFORMATION")
print("=" * 60)

print(f"PyTorch version: {torch.__version__}")
print(f"MPS available: {torch.backends.mps.is_available()}")
print(f"Selected device: {device}")


# ============================================================
# 4. LOAD EMBEDDING MODEL
# ============================================================

print("\nLoading embedding model...")

model = SentenceTransformer(
    MODEL_NAME,
    device=device
)

tokenizer = model.tokenizer

embedding_dimension = model.get_sentence_embedding_dimension()

max_sequence_length = model.max_seq_length

special_tokens = tokenizer.num_special_tokens_to_add(
    pair=False
)

available_tokens = max_sequence_length - special_tokens


print("\n" + "=" * 60)
print("MODEL INFORMATION")
print("=" * 60)

print(f"Model: {MODEL_NAME}")
print(f"Device: {model.device}")
print(f"Embedding dimensions: {embedding_dimension}")
print(f"Maximum sequence length: {max_sequence_length}")
print(f"Special tokens: {special_tokens}")
print(f"Available content tokens: {available_tokens}")


# ============================================================
# 5. LOAD CHUNKS
# ============================================================

all_chunks = []

json_files = sorted(INPUT_DIR.glob("*.json"))

if not json_files:
    raise FileNotFoundError(
        f"No chunk files found in {INPUT_DIR}"
    )


print("\n" + "=" * 60)
print("LOADING CHUNKS")
print("=" * 60)


for file_path in json_files:

    with open(file_path, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    print(f"{file_path.name}: {len(chunks)} chunks")

    all_chunks.extend(chunks)


if not all_chunks:
    raise ValueError("No chunks available for embedding.")


texts = [chunk["text"] for chunk in all_chunks]

chunk_ids = [chunk["chunk_id"] for chunk in all_chunks]


# Validate unique chunk identifiers
if len(chunk_ids) != len(set(chunk_ids)):
    raise ValueError("Duplicate chunk IDs detected.")


# Validate empty content
if any(not text.strip() for text in texts):
    raise ValueError("Empty chunks detected.")


print(f"\nTotal documents: {len(json_files)}")
print(f"Total chunks: {len(all_chunks)}")


# ============================================================
# 6. VALIDATE USING BGE TOKENIZER
# ============================================================

print("\nValidating token counts...")

token_counts = []

oversized_chunks = []


for chunk in all_chunks:

    token_ids = tokenizer.encode(
        chunk["text"],
        add_special_tokens=False,
        truncation=False,
        verbose=False
    )

    token_count = len(token_ids)

    token_counts.append(token_count)

    # Preserve original token count and add BGE token count
    chunk["embedding_token_count"] = token_count

    if token_count > available_tokens:

        oversized_chunks.append({
            "chunk_id": chunk["chunk_id"],
            "token_count": token_count
        })


print("\n" + "=" * 60)
print("TOKEN VALIDATION")
print("=" * 60)

print(f"Total tokens: {sum(token_counts):,}")
print(f"Average tokens: {np.mean(token_counts):.2f}")
print(f"Minimum tokens: {min(token_counts)}")
print(f"Maximum tokens: {max(token_counts)}")
print(f"Oversized chunks: {len(oversized_chunks)}")


if oversized_chunks:

    print("\nOversized chunk examples:")

    for chunk in oversized_chunks[:10]:
        print(chunk)

    raise ValueError(
        "Some chunks exceed the embedding model's limit."
    )


# ============================================================
# 7. GENERATE EMBEDDINGS
# ============================================================

print("\n" + "=" * 60)
print("GENERATING EMBEDDINGS")
print("=" * 60)

start_time = time.perf_counter()


embeddings = model.encode(
    texts,
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=NORMALIZE_EMBEDDINGS
)


elapsed_time = time.perf_counter() - start_time


# ============================================================
# 8. VALIDATE EMBEDDINGS
# ============================================================

expected_shape = (
    len(all_chunks),
    embedding_dimension
)


if embeddings.shape != expected_shape:

    raise ValueError(
        f"Expected shape {expected_shape}, "
        f"received {embeddings.shape}"
    )


# Check for NaN and infinite values
if not np.isfinite(embeddings).all():

    raise ValueError(
        "Embeddings contain invalid numerical values."
    )


# Calculate vector magnitudes
norms = np.linalg.norm(embeddings, axis=1)


# Check normalisation
if NORMALIZE_EMBEDDINGS:

    if not np.allclose(norms, 1.0, atol=1e-4):

        raise ValueError(
            "Embedding normalisation validation failed."
        )


# ============================================================
# 9. SAVE EMBEDDINGS
# ============================================================

embedding_path = OUTPUT_DIR / "embeddings.npy"

np.save(embedding_path, embeddings)


# ============================================================
# 10. SAVE CHUNK METADATA
# ============================================================

metadata_path = OUTPUT_DIR / "chunks.json"

with open(metadata_path, "w", encoding="utf-8") as file:

    json.dump(
        all_chunks,
        file,
        indent=4,
        ensure_ascii=False
    )


# ============================================================
# 11. SAVE MODEL CONFIGURATION
# ============================================================

config = {
    "model_name": MODEL_NAME,
    "embedding_dimension": embedding_dimension,
    "max_sequence_length": max_sequence_length,
    "batch_size": BATCH_SIZE,
    "normalized": NORMALIZE_EMBEDDINGS,
    "device": device,
    "total_chunks": len(all_chunks),
    "total_tokens": sum(token_counts),
    "embedding_dtype": str(embeddings.dtype),
    "generation_time_seconds": round(elapsed_time, 3)
}


config_path = OUTPUT_DIR / "embedding_config.json"

with open(config_path, "w", encoding="utf-8") as file:

    json.dump(config, file, indent=4)


# ============================================================
# 12. DISPLAY SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("EMBEDDING SUMMARY")
print("=" * 60)

print(f"Model: {MODEL_NAME}")
print(f"Device: {device}")
print(f"Total embeddings: {len(embeddings)}")
print(f"Embedding shape: {embeddings.shape}")
print(f"Data type: {embeddings.dtype}")

print(
    f"Memory usage: "
    f"{embeddings.nbytes / 1024**2:.2f} MB"
)

print(f"Generation time: {elapsed_time:.2f} seconds")

print(
    f"Throughput: "
    f"{len(embeddings) / elapsed_time:.2f} chunks/sec"
)

print(f"Minimum vector norm: {norms.min():.6f}")
print(f"Maximum vector norm: {norms.max():.6f}")
print(f"Average vector norm: {norms.mean():.6f}")

print("\nFirst embedding - first 10 dimensions:")
print(embeddings[0][:10])

print("\nFILES GENERATED")

print(embedding_path)
print(metadata_path)
print(config_path)

print("\nEmbedding generation completed successfully.")