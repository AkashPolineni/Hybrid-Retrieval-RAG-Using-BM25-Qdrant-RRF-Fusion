"""
Qdrant client wrapper. Qdrant is free and self-hosted (see docker-compose.yml)
— unlike a managed vector DB, there's no usage-based bill. It also supports
incremental upserts, so re-ingesting a paper doesn't require rebuilding the
whole index, unlike a flat FAISS file.
"""
from __future__ import annotations

import uuid

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels


def get_client(host: str, port: int) -> QdrantClient:
    return QdrantClient(host=host, port=port)


def ensure_collection(client: QdrantClient, collection: str, dim: int) -> None:
    existing = [c.name for c in client.get_collections().collections]
    if collection not in existing:
        client.create_collection(
            collection_name=collection,
            vectors_config=qmodels.VectorParams(size=dim, distance=qmodels.Distance.COSINE),
        )


# Qdrant rejects request bodies over 32 MB by default, and a point with a
# 384-number vector takes about 9 KB of JSON, so points are sent in batches.
UPSERT_BATCH_SIZE = 256


def _chunk_id_to_point_id(chunk_id: str) -> str:
    # Qdrant point IDs must be UUIDs or unsigned ints; derive a stable UUID
    # from the chunk_id so re-upserting the same chunk overwrites it.
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def upsert_chunks(
    client: QdrantClient,
    collection: str,
    chunk_ids: list[str],
    embeddings: np.ndarray,
    payloads: list[dict],
) -> None:
    points = [
        qmodels.PointStruct(
            id=_chunk_id_to_point_id(cid),
            vector=emb.tolist(),
            payload={**payload, "chunk_id": cid},
        )
        for cid, emb, payload in zip(chunk_ids, embeddings, payloads)
    ]
    for start in range(0, len(points), UPSERT_BATCH_SIZE):
        client.upsert(collection_name=collection, points=points[start : start + UPSERT_BATCH_SIZE])


def dense_search(
    client: QdrantClient, collection: str, query_vector: np.ndarray, top_k: int
) -> list[tuple[str, float]]:
    response = client.query_points(
        collection_name=collection, query=query_vector.tolist(), limit=top_k
    )
    return [(pt.payload["chunk_id"], float(pt.score)) for pt in response.points]


def fetch_chunks(client: QdrantClient, collection: str, chunk_ids: list[str]) -> list[dict]:
    """Fetch many chunks in one request, in the order given. Qdrant doesn't
    promise to keep the order of the ids, so it is restored here. Ids that
    aren't in the collection are skipped."""
    if not chunk_ids:
        return []
    points = client.retrieve(
        collection_name=collection,
        ids=[_chunk_id_to_point_id(cid) for cid in chunk_ids],
        with_payload=True,
    )
    payloads = {pt.payload["chunk_id"]: pt.payload for pt in points}
    return [
        {
            "chunk_id": cid,
            "text": payloads[cid]["text"],
            "source": payloads[cid]["source"],
            "section": payloads[cid].get("section", ""),
            "cited_refs": payloads[cid].get("cited_refs", []),
        }
        for cid in chunk_ids
        if cid in payloads
    ]


def _document_filter(doc_id: str) -> qmodels.Filter:
    return qmodels.Filter(
        must=[qmodels.FieldCondition(key="doc_id", match=qmodels.MatchValue(value=doc_id))]
    )


def count_document(client: QdrantClient, collection: str, doc_id: str) -> int:
    return client.count(collection_name=collection, count_filter=_document_filter(doc_id)).count


def delete_document(client: QdrantClient, collection: str, doc_id: str) -> None:
    client.delete(
        collection_name=collection,
        points_selector=qmodels.FilterSelector(filter=_document_filter(doc_id)),
    )
