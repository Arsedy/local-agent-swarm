"""Pluggable OpenAI-compatible + Rerank client targeting native host inference.

All LLM, embedding, and reranker calls from Docker containers route through this
client to INFERENCE_BASE_URL (for example http://host.docker.internal:8000/v1).
"""

from __future__ import annotations

import asyncio
import math
import re
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass(frozen=True)
class RerankResult:
    """Single reranked document reference and normalized relevance score."""

    index: int
    score: float
    document: str


class InferenceClientError(RuntimeError):
    """Raised when the native host inference endpoint fails or returns invalid data."""


class InferenceClient:
    """Async client for host LLM completions, embeddings, and reranking."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "local-no-key-required",
        timeout_seconds: float = 120.0,
        rerank_mode: str = "auto",
        max_retries: int = 2,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.rerank_mode = rerank_mode.lower().strip()
        self.max_retries = max_retries
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds, connect=10.0),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )

    async def aclose(self) -> None:
        """Close the underlying HTTP connection pool."""
        await self._client.aclose()

    async def __aenter__(self) -> InferenceClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    def _root_base_url(self) -> str:
        if self.base_url.endswith("/v1"):
            return self.base_url[:-3]
        return self.base_url

    async def _post_json(self, url: str, payload: dict[str, Any]) -> httpx.Response:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = await self._client.post(url, json=payload)
                if response.status_code in {429, 502, 503, 504} and attempt < self.max_retries:
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue
                return response
            except (httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue
        raise InferenceClientError(
            f"Host inference unreachable at {url}: {last_exc}"
        ) from last_exc

    async def list_models(self) -> list[str]:
        """Query /v1/models on the host inference server."""
        url = f"{self.base_url}/models"
        response = await self._client.get(url)
        response.raise_for_status()
        data = response.json()
        models = data.get("data") or data.get("models") or []
        return [
            str(item.get("id") or item.get("name"))
            for item in models
            if isinstance(item, dict) and (item.get("id") or item.get("name"))
        ]

    async def chat_completions(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Call OpenAI-compatible /v1/chat/completions preserving exact message ordering."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if extra:
            payload.update(extra)

        response = await self._post_json(f"{self.base_url}/chat/completions", payload)
        if response.status_code >= 400:
            raise InferenceClientError(
                f"chat/completions failed ({response.status_code}): {response.text[:500]}"
            )
        return response.json()

    async def embed(
        self,
        *,
        model: str,
        texts: list[str],
    ) -> list[list[float]]:
        """Generate dense embedding vectors via /v1/embeddings."""
        if not texts:
            return []
        payload = {
            "model": model,
            "input": texts,
        }
        response = await self._post_json(f"{self.base_url}/embeddings", payload)
        if response.status_code >= 400:
            raise InferenceClientError(
                f"embeddings failed ({response.status_code}): {response.text[:500]}"
            )
        data = response.json()
        items = sorted(data.get("data", []), key=lambda item: int(item.get("index", 0)))
        vectors = [list(map(float, item["embedding"])) for item in items if "embedding" in item]
        if len(vectors) != len(texts):
            raise InferenceClientError(
                f"Embedding count mismatch: expected {len(texts)}, got {len(vectors)}"
            )
        return vectors

    async def rerank(
        self,
        *,
        model: str,
        query: str,
        documents: list[str],
        top_n: int = 5,
    ) -> list[RerankResult]:
        """Rerank candidate documents using native /rerank or prompt-logit scoring fallback."""
        if not documents:
            return []
        top_n = max(1, min(top_n, len(documents)))

        if self.rerank_mode != "prompt_score":
            native = await self._try_native_rerank(
                model=model,
                query=query,
                documents=documents,
                top_n=top_n,
            )
            if native is not None:
                return native
            if self.rerank_mode == "cohere":
                raise InferenceClientError(
                    "RERANK_MODE=cohere selected, but host /rerank endpoint is unavailable."
                )

        return await self._prompt_score_rerank(
            model=model,
            query=query,
            documents=documents,
            top_n=top_n,
        )

    async def _try_native_rerank(
        self,
        *,
        model: str,
        query: str,
        documents: list[str],
        top_n: int,
    ) -> list[RerankResult] | None:
        payload = {
            "model": model,
            "query": query,
            "documents": documents,
            "top_n": top_n,
            "return_documents": False,
        }
        candidate_urls = [
            f"{self.base_url}/rerank",
            f"{self._root_base_url()}/rerank",
        ]
        for url in dict.fromkeys(candidate_urls):
            try:
                response = await self._post_json(url, payload)
            except InferenceClientError:
                continue
            if response.status_code in {404, 405, 501}:
                continue
            if response.status_code >= 400:
                continue
            body = response.json()
            raw_results = body.get("results") or body.get("data")
            if not isinstance(raw_results, list):
                continue

            parsed: list[RerankResult] = []
            for item in raw_results:
                if not isinstance(item, dict) or "index" not in item:
                    continue
                idx = int(item["index"])
                if not 0 <= idx < len(documents):
                    continue
                score = float(
                    item.get("relevance_score", item.get("score", 0.0))
                )
                parsed.append(RerankResult(index=idx, score=score, document=documents[idx]))
            if parsed:
                parsed.sort(key=lambda r: r.score, reverse=True)
                return parsed[:top_n]
        return None

    async def _prompt_score_rerank(
        self,
        *,
        model: str,
        query: str,
        documents: list[str],
        top_n: int,
    ) -> list[RerankResult]:
        """Fallback adapter for servers without /v1/rerank (e.g. Ollama)."""
        semaphore = asyncio.Semaphore(4)

        async def score_one(idx: int, doc: str) -> RerankResult:
            snippet = doc[:1800]
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a code relevance scorer. Given a query and a code snippet, "
                        "respond ONLY with a single floating-point relevance score between 0.0 and 1.0."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Query:\n{query}\n\nCode Snippet:\n{snippet}\n\nScore (0.0-1.0):",
                },
            ]
            async with semaphore:
                try:
                    data = await self.chat_completions(
                        model=model,
                        messages=messages,
                        temperature=0.0,
                        max_tokens=8,
                        extra={"logprobs": True, "top_logprobs": 3},
                    )
                    score = _extract_score_from_completion(data)
                except InferenceClientError:
                    score = _lexical_overlap_score(query, doc)
            return RerankResult(index=idx, score=score, document=doc)

        scored = await asyncio.gather(*(score_one(i, d) for i, d in enumerate(documents)))
        scored_list = list(scored)
        scored_list.sort(key=lambda r: r.score, reverse=True)
        return scored_list[:top_n]


def _extract_score_from_completion(data: dict[str, Any]) -> float:
    choices = data.get("choices") or []
    if not choices:
        return 0.0
    choice = choices[0]
    content = str((choice.get("message") or {}).get("content") or "").strip()
    match = re.search(r"(1\.0+|0?\.\d+|1|0)", content)
    if match:
        return max(0.0, min(1.0, float(match.group(1))))

    logprobs = choice.get("logprobs") or {}
    token_entries = logprobs.get("content") or []
    if token_entries and isinstance(token_entries[0], dict):
        top_lp = token_entries[0].get("top_logprobs") or []
        for entry in top_lp:
            tok = str(entry.get("token", "")).strip().lower()
            lp = entry.get("logprob")
            if tok in {"yes", "relevant", "1"} and isinstance(lp, (int, float)):
                return max(0.0, min(1.0, math.exp(lp)))
    return 0.0


def _lexical_overlap_score(query: str, document: str) -> float:
    q_terms = {t for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]{1,}", query.lower())}
    if not q_terms:
        return 0.0
    d_terms = {t for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]{1,}", document.lower())}
    return len(q_terms & d_terms) / len(q_terms)
