"""Incremental Dual-Track Hybrid RAG ingestion pipeline.

- Computes SHA-256 per file against Postgres `indexed_files` to skip unchanged files.
- Uses tree-sitter AST boundaries (with safe line-based fallback) to chunk code.
- Generates dense vectors via INFERENCE_BASE_URL/embeddings and BM25 sparse vectors
  via fastembed (with deterministic local BM25 hashing fallback).
- Atomically deletes old Qdrant points for a modified file_path before upserting.
"""

from __future__ import annotations

import hashlib
import os
import re
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qdrant_client import AsyncQdrantClient, models

from gateway.mind import MindStore
from gateway.workspace import IGNORED_DIRS
from shared.inference_client import InferenceClient

SPARSE_HASH_DIM = 65536
TEXT_EXTENSIONS = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs",
    ".go", ".rs", ".java", ".kt", ".c", ".h", ".cpp", ".hpp",
    ".sql", ".md", ".yaml", ".yml", ".toml", ".json", ".sh",
}

_TS_EXT_MAP = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".go": "go",
    ".rs": "rust",
}

_TS_CHUNK_TYPES = {
    "function_definition",
    "async_function_definition",
    "class_definition",
    "decorated_definition",
    "function_declaration",
    "class_declaration",
    "method_definition",
    "export_statement",
    "function_item",
    "struct_item",
    "impl_item",
    "type_declaration",
}


@dataclass(frozen=True)
class CodeChunk:
    """Single AST or line-window chunk extracted from a source file."""

    file_path: str
    chunk_index: int
    start_line: int
    end_line: int
    symbol_type: str
    content: str


class SparseVectorizer:
    """Produces Qdrant sparse vectors via fastembed Qdrant/bm25 or local hashing BM25."""

    def __init__(self) -> None:
        self._model: Any | None = None
        self._load_attempted = False

    def _ensure_model(self) -> Any | None:
        if self._load_attempted:
            return self._model
        self._load_attempted = True
        try:
            from fastembed import SparseTextEmbedding  # type: ignore

            self._model = SparseTextEmbedding(model_name="Qdrant/bm25")
        except Exception:
            self._model = None
        return self._model

    def encode_documents(self, texts: list[str]) -> list[models.SparseVector]:
        if not texts:
            return []
        model = self._ensure_model()
        if model is not None:
            try:
                embeddings = list(model.embed(texts))
                return [
                    models.SparseVector(
                        indices=[int(i) for i in emb.indices],
                        values=[float(v) for v in emb.values],
                    )
                    for emb in embeddings
                ]
            except Exception:
                pass
        return [_local_bm25_sparse(text) for text in texts]

    def encode_query(self, text: str) -> models.SparseVector:
        model = self._ensure_model()
        if model is not None:
            try:
                emb = next(iter(model.query_embed(text)))
                return models.SparseVector(
                    indices=[int(i) for i in emb.indices],
                    values=[float(v) for v in emb.values],
                )
            except Exception:
                pass
        return _local_bm25_sparse(text)


def _local_bm25_sparse(text: str) -> models.SparseVector:
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]{1,}", text.lower())
    if not tokens:
        return models.SparseVector(indices=[0], values=[0.0])
    counts = Counter(tokens)
    k1 = 1.5
    index_weights: dict[int, float] = {}
    for tok, tf in counts.items():
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest()
        idx = int.from_bytes(digest, "big") % SPARSE_HASH_DIM
        bm25_tf = (tf * (k1 + 1.0)) / (tf + k1)
        index_weights[idx] = index_weights.get(idx, 0.0) + bm25_tf
    sorted_items = sorted(index_weights.items(), key=lambda x: x[0])
    return models.SparseVector(
        indices=[k for k, _ in sorted_items],
        values=[float(v) for _, v in sorted_items],
    )


def _get_ts_parser(lang_name: str) -> Any | None:
    try:
        from tree_sitter import Language, Parser  # type: ignore

        module_map = {
            "python": ("tree_sitter_python", "language"),
            "javascript": ("tree_sitter_javascript", "language"),
            "typescript": ("tree_sitter_typescript", "language_typescript"),
            "tsx": ("tree_sitter_typescript", "language_tsx"),
            "go": ("tree_sitter_go", "language"),
            "rust": ("tree_sitter_rust", "language"),
        }
        mod_info = module_map.get(lang_name)
        if not mod_info:
            return None
        mod = __import__(mod_info[0])
        lang_fn = getattr(mod, mod_info[1])
        language = Language(lang_fn())
        return Parser(language)
    except Exception:
        return None


def chunk_source_file(file_path: str, text: str, max_chunk_chars: int = 2400) -> list[CodeChunk]:
    """Chunk source code by tree-sitter class/function AST boundaries with line fallback."""
    if not text.strip():
        return []

    ext = Path(file_path).suffix.lower()
    lang_name = _TS_EXT_MAP.get(ext)
    if lang_name:
        parser = _get_ts_parser(lang_name)
        if parser is not None:
            ast_chunks = _chunk_with_tree_sitter(parser, file_path, text, max_chunk_chars)
            if ast_chunks:
                return ast_chunks

    return _chunk_by_lines(file_path, text)


def _chunk_with_tree_sitter(
    parser: Any,
    file_path: str,
    text: str,
    max_chunk_chars: int,
) -> list[CodeChunk]:
    raw_bytes = text.encode("utf-8", errors="replace")
    tree = parser.parse(raw_bytes)
    root = tree.root_node

    spans: list[tuple[int, int, str, str]] = []
    for child in root.children:
        if child.type in _TS_CHUNK_TYPES:
            snippet = raw_bytes[child.start_byte : child.end_byte].decode("utf-8", errors="replace")
            if snippet.strip():
                spans.append(
                    (child.start_point[0] + 1, child.end_point[0] + 1, child.type, snippet)
                )

    if not spans:
        return []

    # Collect module header lines before the first AST symbol so imports/docstrings stay indexed.
    lines = text.splitlines()
    first_start = spans[0][0]
    chunks: list[CodeChunk] = []
    if first_start > 1:
        header = "\n".join(lines[: first_start - 1]).strip()
        if header:
            chunks.append(
                CodeChunk(
                    file_path=file_path,
                    chunk_index=len(chunks),
                    start_line=1,
                    end_line=first_start - 1,
                    symbol_type="module_header",
                    content=header,
                )
            )

    for start_line, end_line, sym_type, snippet in spans:
        if len(snippet) <= max_chunk_chars:
            chunks.append(
                CodeChunk(
                    file_path=file_path,
                    chunk_index=len(chunks),
                    start_line=start_line,
                    end_line=end_line,
                    symbol_type=sym_type,
                    content=snippet,
                )
            )
        else:
            sub_chunks = _chunk_by_lines(
                file_path,
                snippet,
                start_offset=start_line - 1,
                symbol_type=sym_type,
            )
            for sub in sub_chunks:
                chunks.append(
                    CodeChunk(
                        file_path=file_path,
                        chunk_index=len(chunks),
                        start_line=sub.start_line,
                        end_line=sub.end_line,
                        symbol_type=sub.symbol_type,
                        content=sub.content,
                    )
                )
    return chunks


def _chunk_by_lines(
    file_path: str,
    text: str,
    *,
    window_lines: int = 60,
    overlap_lines: int = 10,
    start_offset: int = 0,
    symbol_type: str = "line_window",
) -> list[CodeChunk]:
    lines = text.splitlines()
    if not lines:
        return []
    chunks: list[CodeChunk] = []
    step = max(1, window_lines - overlap_lines)
    idx = 0
    for pos in range(0, len(lines), step):
        slice_lines = lines[pos : pos + window_lines]
        content = "\n".join(slice_lines).strip()
        if content:
            chunks.append(
                CodeChunk(
                    file_path=file_path,
                    chunk_index=idx,
                    start_line=start_offset + pos + 1,
                    end_line=start_offset + pos + len(slice_lines),
                    symbol_type=symbol_type,
                    content=content,
                )
            )
            idx += 1
        if pos + window_lines >= len(lines):
            break
    return chunks


def _point_uuid(file_path: str, chunk_index: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{file_path}#{chunk_index}"))


class CodebaseIngestor:
    """Incremental SHA-256 + Hybrid Vector ingestor into Qdrant and Postgres."""

    def __init__(
        self,
        *,
        qdrant: AsyncQdrantClient,
        collection_name: str,
        embedding_dim: int,
        embedding_model: str,
        inference: InferenceClient,
        mind: MindStore,
        repo_path: Path,
        sparse_vectorizer: SparseVectorizer | None = None,
    ) -> None:
        self.qdrant = qdrant
        self.collection_name = collection_name
        self.embedding_dim = embedding_dim
        self.embedding_model = embedding_model
        self.inference = inference
        self.mind = mind
        self.repo_path = repo_path.resolve()
        self.sparse = sparse_vectorizer or SparseVectorizer()

    async def ensure_collection(self) -> None:
        """Create the dual-track dense + sparse Qdrant collection if absent."""
        exists = await self.qdrant.collection_exists(self.collection_name)
        if exists:
            return
        await self.qdrant.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=self.embedding_dim,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(
                    index=models.SparseIndexParams(on_disk=False),
                )
            },
        )
        await self.qdrant.create_payload_index(
            collection_name=self.collection_name,
            field_name="file_path",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )

    def _discover_indexable_files(self) -> list[str]:
        files: list[str] = []
        for dirpath, dirnames, filenames in os.walk(self.repo_path):
            dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
            for name in sorted(filenames):
                full = Path(dirpath) / name
                if full.suffix.lower() not in TEXT_EXTENSIONS:
                    continue
                if full.stat().st_size > 512_000:
                    continue
                files.append(full.relative_to(self.repo_path).as_posix())
        return files

    async def _delete_file_points(self, file_path: str) -> None:
        await self.qdrant.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="file_path",
                            match=models.MatchValue(value=file_path),
                        )
                    ]
                )
            ),
            wait=True,
        )

    async def ingest(
        self,
        *,
        paths: list[str] | None = None,
        deleted_paths: list[str] | None = None,
        full_scan: bool = False,
    ) -> dict[str, Any]:
        """Incrementally index changed files and purge deleted files."""
        await self.ensure_collection()
        existing_hashes = await self.mind.get_indexed_file_hashes()

        if paths is not None and not full_scan:
            candidates = sorted({p.strip().lstrip("./") for p in paths if p.strip()})
        else:
            candidates = self._discover_indexable_files()

        deleted_set = set(deleted_paths or [])
        if full_scan or paths is None:
            candidate_set = set(candidates)
            deleted_set |= {p for p in existing_hashes if p not in candidate_set}

        deleted_count = 0
        for del_path in sorted(deleted_set):
            await self._delete_file_points(del_path)
            await self.mind.delete_indexed_file(del_path)
            deleted_count += 1

        indexed_count = 0
        skipped_count = 0
        total_chunks = 0
        errors: list[str] = []

        for rel_path in candidates:
            full_path = (self.repo_path / rel_path).resolve()
            if not full_path.exists() or not full_path.is_file():
                continue
            raw_bytes = full_path.read_bytes()
            sha256 = hashlib.sha256(raw_bytes).hexdigest()
            if not full_scan and existing_hashes.get(rel_path) == sha256:
                skipped_count += 1
                continue

            text = raw_bytes.decode("utf-8", errors="replace")
            chunks = chunk_source_file(rel_path, text)
            await self._delete_file_points(rel_path)

            if not chunks:
                await self.mind.upsert_indexed_file(rel_path, sha256, 0)
                indexed_count += 1
                continue

            texts_for_embed = [
                f"# File: {c.file_path} (lines {c.start_line}-{c.end_line}, {c.symbol_type})\n{c.content}"
                for c in chunks
            ]
            try:
                dense_vectors = await self.inference.embed(
                    model=self.embedding_model,
                    texts=texts_for_embed,
                )
            except Exception as exc:
                errors.append(f"{rel_path}: {exc}")
                continue

            sparse_vectors = self.sparse.encode_documents(texts_for_embed)
            points = [
                models.PointStruct(
                    id=_point_uuid(c.file_path, c.chunk_index),
                    vector={
                        "dense": dense_vectors[i],
                        "sparse": sparse_vectors[i],
                    },
                    payload={
                        "file_path": c.file_path,
                        "chunk_index": c.chunk_index,
                        "start_line": c.start_line,
                        "end_line": c.end_line,
                        "symbol_type": c.symbol_type,
                        "content": c.content,
                    },
                )
                for i, c in enumerate(chunks)
            ]
            await self.qdrant.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )
            await self.mind.upsert_indexed_file(rel_path, sha256, len(chunks))
            indexed_count += 1
            total_chunks += len(chunks)

        return {
            "indexed_files": indexed_count,
            "skipped_unchanged": skipped_count,
            "deleted_files": deleted_count,
            "upserted_chunks": total_chunks,
            "errors": errors,
        }
