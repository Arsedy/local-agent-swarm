"""Dual-Track Hybrid RAG Retrieval: Dense + Sparse RRF (top 30) -> Reranker (top 5)."""

from __future__ import annotations

from typing import Any

from qdrant_client import AsyncQdrantClient, models

from gateway.ingest import SparseVectorizer
from shared.inference_client import InferenceClient

MAX_CONTEXT_CHARS = 14000  # ~3,500 tokens budget


class HybridRetriever:
    """Combines Qdrant RRF fusion with native host reranking."""

    def __init__(
        self,
        *,
        qdrant: AsyncQdrantClient,
        collection_name: str,
        embedding_model: str,
        reranker_model: str,
        inference: InferenceClient,
        sparse_vectorizer: SparseVectorizer | None = None,
    ) -> None:
        self.qdrant = qdrant
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.reranker_model = reranker_model
        self.inference = inference
        self.sparse = sparse_vectorizer or SparseVectorizer()

    async def search(
        self,
        query: str,
        *,
        prefetch_limit: int = 30,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Run hybrid Dense+BM25 RRF fusion, then rerank down to top_k within token cap."""
        exists = await self.qdrant.collection_exists(self.collection_name)
        if not exists:
            return []

        dense_vec = (
            await self.inference.embed(model=self.embedding_model, texts=[query])
        )[0]
        sparse_vec = self.sparse.encode_query(query)

        response = await self.qdrant.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(query=dense_vec, using="dense", limit=prefetch_limit),
                models.Prefetch(query=sparse_vec, using="sparse", limit=prefetch_limit),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=prefetch_limit,
            with_payload=True,
        )

        candidates = list(response.points or [])
        if not candidates:
            return []

        documents: list[str] = []
        payloads: list[dict[str, Any]] = []
        for point in candidates:
            payload = dict(point.payload or {})
            payload["rrf_score"] = float(point.score or 0.0)
            payloads.append(payload)
            documents.append(
                f"File: {payload.get('file_path')} "
                f"(L{payload.get('start_line')}-{payload.get('end_line')}, "
                f"{payload.get('symbol_type')})\n{payload.get('content', '')}"
            )

        reranked = await self.inference.rerank(
            model=self.reranker_model,
            query=query,
            documents=documents,
            top_n=min(top_k, len(documents)),
        )

        results: list[dict[str, Any]] = []
        total_chars = 0
        for item in reranked:
            payload = payloads[item.index]
            content = str(payload.get("content", ""))
            remaining = MAX_CONTEXT_CHARS - total_chars
            if remaining <= 200:
                break
            if len(content) > remaining:
                content = content[:remaining] + "\n... [truncated to 3.5K token cap]"
            total_chars += len(content)
            results.append(
                {
                    "file_path": payload.get("file_path"),
                    "start_line": payload.get("start_line"),
                    "end_line": payload.get("end_line"),
                    "symbol_type": payload.get("symbol_type"),
                    "rrf_score": payload.get("rrf_score"),
                    "rerank_score": round(item.score, 4),
                    "content": content,
                }
            )
        return results
