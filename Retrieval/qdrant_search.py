import json
import time
import torch

from pathlib import Path
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATABASE_DIR = BASE_DIR / "Data" / "qdrant"

CONFIG_PATH = (
    BASE_DIR
    / "Data"
    / "processed"
    / "embeddings"
    / "embedding_config.json"
)

COLLECTION_NAME = "document_chunks"

TOP_K = 5


# ============================================================
# 2. LOAD MODEL CONFIGURATION
# ============================================================

with open(CONFIG_PATH, encoding="utf-8") as file:
    config = json.load(file)


MODEL_NAME = config["model_name"]


# ============================================================
# 3. LOAD EMBEDDING MODEL
# ============================================================

device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

print("Loading embedding model...")

model = SentenceTransformer(
    MODEL_NAME,
    device=device
)


# ============================================================
# 4. GENERATE QUERY EMBEDDING
# ============================================================

def embed_query(query):

    instruction = (
        "Represent this sentence for searching "
        "relevant passages: "
    )

    return model.encode(
        instruction + query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )


# ============================================================
# 5. QDRANT SEMANTIC SEARCH
# ============================================================

def semantic_search(client, query, top_k=5):

    start_time = time.perf_counter()

    query_embedding = embed_query(query)

    embedding_time = time.perf_counter() - start_time

    search_start = time.perf_counter()

    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding.tolist(),
        limit=top_k,
        with_payload=True,
        with_vectors=False
    )

    search_time = time.perf_counter() - search_start

    results = []

    for rank, point in enumerate(response.points, start=1):

        payload = point.payload

        results.append({
            "rank": rank,
            "score": point.score,
            "chunk_id": payload["chunk_id"],
            "document": payload["document_name"],
            "page": payload["page_number"],
            "section_path": payload["section_path"],
            "text": payload["text"],
            "token_count": payload["embedding_token_count"]
        })

    print("\nPERFORMANCE")

    print(
        f"Query embedding: "
        f"{embedding_time * 1000:.2f} ms"
    )

    print(
        f"Qdrant search: "
        f"{search_time * 1000:.2f} ms"
    )

    print(
        f"Total measured latency: "
        f"{(embedding_time + search_time) * 1000:.2f} ms"
    )

    return results


# ============================================================
# 6. DISPLAY RESULTS
# ============================================================

def display_results(results):

    for result in results:

        print("\n" + "=" * 70)

        print(f"Rank: {result['rank']}")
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
# 7. DATABASE CONNECTION AND INTERACTIVE SEARCH
# ============================================================

if __name__ == "__main__":

    client = QdrantClient(
        path=str(DATABASE_DIR)
    )

    try:

        if not client.collection_exists(COLLECTION_NAME):
            raise ValueError("Collection does not exist.")

        total_points = client.count(
            collection_name=COLLECTION_NAME,
            exact=True
        ).count

        print("\n" + "=" * 60)
        print("QDRANT SEARCH CONFIGURATION")
        print("=" * 60)

        print(f"Collection: {COLLECTION_NAME}")
        print(f"Total vectors: {total_points}")
        print(f"Model: {MODEL_NAME}")
        print(f"Device: {device}")

        print("\nSemantic search is ready.")
        print("Type 'exit' to quit.")

        while True:

            query = input(
                "\nEnter your question: "
            ).strip()

            if query.lower() == "exit":
                break

            if not query:
                continue

            results = semantic_search(
                client,
                query,
                top_k=TOP_K
            )

            display_results(results)

    finally:

        client.close()