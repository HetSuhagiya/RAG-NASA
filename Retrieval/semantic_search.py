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

EMBEDDING_DIR = (
    BASE_DIR / "Data" / "processed" / "embeddings"
)

TOP_K = 5

REQUIRED_FILES = (
    EMBEDDING_DIR / "embeddings.npy",
    EMBEDDING_DIR / "chunks.json",
    EMBEDDING_DIR / "embedding_config.json",
)

missing_files = [path for path in REQUIRED_FILES if not path.exists()]

if missing_files:
    missing_list = ", ".join(str(path) for path in missing_files)
    raise FileNotFoundError(
        "Missing embedding files: "
        f"{missing_list}. Restore Data/processed/embeddings "
        "or regenerate them together."
    )


# ============================================================
# 2. LOAD EMBEDDINGS
# ============================================================

embeddings = np.load(
    EMBEDDING_DIR / "embeddings.npy"
)


# Load corresponding chunks
with open(
    EMBEDDING_DIR / "chunks.json",
    encoding="utf-8"
) as file:

    chunks = json.load(file)


# Load model configuration
with open(
    EMBEDDING_DIR / "embedding_config.json",
    encoding="utf-8"
) as file:

    config = json.load(file)


# Validate alignment
if len(embeddings) != len(chunks):
    raise ValueError("Embedding and chunk count mismatch.")


if not config["normalized"]:
    raise ValueError("Expected normalised embeddings.")


print("=" * 60)
print("RETRIEVAL CONFIGURATION")
print("=" * 60)

print(f"Total chunks: {len(chunks)}")
print(f"Embedding shape: {embeddings.shape}")
print(f"Model: {config['model_name']}")


# ============================================================
# 3. LOAD EMBEDDING MODEL
# ============================================================

if torch.backends.mps.is_available():
    device = "mps"

elif torch.cuda.is_available():
    device = "cuda"

else:
    device = "cpu"


model = SentenceTransformer(
    config["model_name"],
    device=device
)


print(f"Device: {device}")


# ============================================================
# 4. QUERY EMBEDDING
# ============================================================

def embed_query(query):

    instruction = (
        "Represent this sentence for searching "
        "relevant passages: "
    )

    query_embedding = model.encode(
        instruction + query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return query_embedding


# ============================================================
# 5. SEMANTIC SEARCH
# ============================================================

def semantic_search(query, top_k=5):

    start_time = time.perf_counter()

    # Generate query embedding
    query_embedding = embed_query(query)

    embedding_time = time.perf_counter() - start_time

    search_start = time.perf_counter()

    # Calculate cosine similarity
    scores = embeddings @ query_embedding

    # Rank results in descending order
    top_indices = np.argsort(-scores)[:top_k]

    search_time = time.perf_counter() - search_start

    results = []

    for rank, index in enumerate(top_indices, start=1):

        chunk = chunks[index]

        results.append({
            "rank": rank,
            "score": float(scores[index]),
            "chunk_id": chunk["chunk_id"],
            "document": chunk["document_name"],
            "page": chunk["page_number"],
            "section_path": chunk["section_path"],
            "text": chunk["text"],
            "token_count": chunk["token_count"]
        })

    print("\nPERFORMANCE")

    print(
        f"Query embedding: "
        f"{embedding_time * 1000:.2f} ms"
    )

    print(
        f"Vector search: "
        f"{search_time * 1000:.2f} ms"
    )

    return results


# ============================================================
# 6. DISPLAY RESULTS
# ============================================================

def display_results(results):

    for result in results:

        print("\n" + "=" * 70)

        print(f"RANK: {result['rank']}")
        print(f"Similarity: {result['score']:.4f}")
        print(f"Document: {result['document']}")
        print(f"Page: {result['page']}")
        print(f"Chunk ID: {result['chunk_id']}")

        section = " > ".join(result["section_path"])

        print(f"Section: {section}")
        print(f"Tokens: {result['token_count']}")

        print("\nRETRIEVED CONTENT")
        print("-" * 70)

        print(result["text"])


# ============================================================
# 7. INTERACTIVE SEARCH
# ============================================================

if __name__ == "__main__":

    print("\nSemantic search is ready.")
    print("Type 'exit' to quit.")

    while True:

        try:
            query = input("\nEnter your question: ").strip()
        except EOFError:
            print()
            break

        if query.lower() == "exit":
            break

        if not query:
            continue

        results = semantic_search(
            query,
            top_k=TOP_K
        )

        display_results(results)