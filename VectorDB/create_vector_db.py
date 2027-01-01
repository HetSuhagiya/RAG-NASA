import json
import uuid
import numpy as np

from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct
)


# ============================================================
# 1. DIRECTORY CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

EMBEDDING_DIR = (
    BASE_DIR / "Data" / "processed" / "embeddings"
)

DATABASE_DIR = BASE_DIR / "Data" / "qdrant"

COLLECTION_NAME = "document_chunks"


# ============================================================
# 2. LOAD EXISTING EMBEDDINGS
# ============================================================

embeddings = np.load(
    EMBEDDING_DIR / "embeddings.npy"
)


with open(
    EMBEDDING_DIR / "chunks.json",
    encoding="utf-8"
) as file:

    chunks = json.load(file)


with open(
    EMBEDDING_DIR / "embedding_config.json",
    encoding="utf-8"
) as file:

    config = json.load(file)


print("=" * 60)
print("INPUT DATA")
print("=" * 60)

print(f"Total chunks: {len(chunks)}")
print(f"Embedding shape: {embeddings.shape}")
print(f"Embedding model: {config['model_name']}")


# ============================================================
# 3. VALIDATE INPUT DATA
# ============================================================

if not chunks:
    raise ValueError("No chunks found.")


if embeddings.shape != (
    len(chunks),
    config["embedding_dimension"]
):
    raise ValueError("Embedding shape mismatch.")


if not np.isfinite(embeddings).all():
    raise ValueError("Invalid embedding values detected.")


chunk_ids = [chunk["chunk_id"] for chunk in chunks]

if len(chunk_ids) != len(set(chunk_ids)):
    raise ValueError("Duplicate chunk IDs detected.")


vector_size = embeddings.shape[1]


# ============================================================
# 4. INITIALISE QDRANT
# ============================================================

client = QdrantClient(
    path=str(DATABASE_DIR)
)


try:

    print("\n" + "=" * 60)
    print("DATABASE CONFIGURATION")
    print("=" * 60)

    print(f"Database path: {DATABASE_DIR}")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Vector dimensions: {vector_size}")
    print("Distance metric: Cosine")


    # ========================================================
    # 5. CREATE COLLECTION
    # ========================================================

    if not client.collection_exists(COLLECTION_NAME):

        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE
            )
        )

        print("\nCollection created successfully.")

    else:

        collection = client.get_collection(
            COLLECTION_NAME
        )

        vector_config = collection.config.params.vectors

        if (
            vector_config.size != vector_size
            or vector_config.distance != Distance.COSINE
        ):
            raise ValueError(
                "Existing collection configuration mismatch."
            )

        print("\nCollection already exists.")


    # ========================================================
    # 6. PREPARE DATABASE POINTS
    # ========================================================

    points = []

    for chunk, embedding in zip(chunks, embeddings):

        point_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                chunk["chunk_id"]
            )
        )

        point = PointStruct(
            id=point_id,
            vector=embedding.tolist(),
            payload={
                **chunk,
                "embedding_model": config["model_name"]
            }
        )

        points.append(point)


    print(f"\nPoints prepared: {len(points)}")


    # ========================================================
    # 7. INSERT VECTORS
    # ========================================================

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
        wait=True
    )

    print("Vector insertion completed.")


    # ========================================================
    # 8. VALIDATE DATABASE
    # ========================================================

    stored_points = client.count(
        collection_name=COLLECTION_NAME,
        exact=True
    ).count


    print("\n" + "=" * 60)
    print("DATABASE VALIDATION")
    print("=" * 60)

    print(f"Expected points: {len(chunks)}")
    print(f"Stored points: {stored_points}")


    if stored_points != len(chunks):

        raise ValueError(
            "Point count mismatch. Check for stale records."
        )


    # ========================================================
    # 9. TEST VECTOR RETRIEVAL
    # ========================================================

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=embeddings[0].tolist(),
        limit=3,
        with_payload=True
    ).points


    print("\nSIMILARITY TEST")

    for result in results:

        print(f"\nScore: {result.score:.6f}")
        print(f"Chunk ID: {result.payload['chunk_id']}")
        print(f"Document: {result.payload['document_name']}")
        print(f"Page: {result.payload['page_number']}")


    if not results or not np.isclose(
        results[0].score,
        1.0,
        atol=1e-5
    ):
        raise ValueError("Self-similarity test failed.")


    print("\nDatabase validation successful.")


finally:

    client.close()