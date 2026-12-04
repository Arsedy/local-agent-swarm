"""FastAPI + FastMCP Unified Gateway entrypoint."""

from __future__ import annotations

import secrets
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from qdrant_client import AsyncQdrantClient

from gateway.config import Settings, get_settings
from gateway.ingest import CodebaseIngestor, SparseVectorizer
from gateway.mcp_tools import GatewayRuntime, create_mcp_server
from gateway.mind import MindStore
from gateway.retrieval import HybridRetriever
from gateway.workspace import collect_branch_diffs, list_repo_files, merge_branches_to_main
from shared.inference_client import InferenceClient


class IngestRequest(BaseModel):
    paths: list[str] | None = None
    deleted_paths: list[str] | None = None
    full_scan: bool = False


class TaskItemInput(BaseModel):
    id: str
    title: str
    description: str
    target_files: list[str] = Field(default_factory=list)
    depends_on: list[str] = Field(default_factory=list)


class CreateTasksRequest(BaseModel):
    parent_goal_id: str
    tasks: list[TaskItemInput]
    project_summary_update: str | None = None


class ClaimTaskRequest(BaseModel):
    worker_id: str
    branch_name: str


class ResolveTaskRequest(BaseModel):
    updated_description: str
    updated_target_files: list[str] | None = None
    reset_retry_count: bool = True


class ProjectSummaryUpdate(BaseModel):
    summary_md: str


class MergeRequest(BaseModel):
    branches: list[str]


settings: Settings = get_settings()
mind_store = MindStore(settings.database_url, settings.redis_url)
inference_client = InferenceClient(
    base_url=settings.inference_base_url,
    api_key=settings.inference_api_key,
    timeout_seconds=settings.inference_timeout_seconds,
    rerank_mode=settings.rerank_mode,
)
qdrant_client = AsyncQdrantClient(url=settings.qdrant_url)
sparse_vectorizer = SparseVectorizer()

ingestor = CodebaseIngestor(
    qdrant=qdrant_client,
    collection_name=settings.qdrant_collection,
    embedding_dim=settings.embedding_dim,
    embedding_model=settings.embedding_model,
    inference=inference_client,
    mind=mind_store,
    repo_path=settings.repo_path,
    sparse_vectorizer=sparse_vectorizer,
)
retriever = HybridRetriever(
    qdrant=qdrant_client,
    collection_name=settings.qdrant_collection,
    embedding_model=settings.embedding_model,
    reranker_model=settings.reranker_model,
    inference=inference_client,
    sparse_vectorizer=sparse_vectorizer,
)
runtime = GatewayRuntime(settings=settings, mind=mind_store, retriever=retriever)
mcp_server = create_mcp_server(runtime)
mcp_asgi_app = mcp_server.streamable_http_app()


@asynccontextmanager
async def lifespan(_: FastAPI):
    await mind_store.startup()
    async with mcp_server.session_manager.run():
        yield
    await inference_client.aclose()
    await qdrant_client.close()
    await mind_store.shutdown()


app = FastAPI(
    title="local-agent-swarm RAG & Mind Gateway",
    version="0.1.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def bearer_auth_middleware(request: Request, call_next):
    if request.url.path == "/health":
        return await call_next(request)

    auth_header = request.headers.get("Authorization", "")
    expected = settings.gateway_api_key
    token = auth_header.removeprefix("Bearer ").strip() if auth_header.startswith("Bearer ") else ""
    if not token or not secrets.compare_digest(token, expected):
        return JSONResponse(
            status_code=status.HTTP_401_UNAUTHORIZED,
            content={"detail": "Missing or invalid Bearer token."},
        )
    return await call_next(request)


def verify_bearer_dep() -> None:
    """Dependency marker for OpenAPI docs."""
    return None


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/status", dependencies=[Depends(verify_bearer_dep)])
async def get_status() -> dict[str, Any]:
    tasks = await mind_store.list_tasks()
    counts: dict[str, int] = {"TODO": 0, "READY": 0, "IN_PROGRESS": 0, "DONE": 0, "BLOCKED": 0}
    for task in tasks:
        st = str(task.get("status", "TODO"))
        counts[st] = counts.get(st, 0) + 1
    locks = await mind_store.get_active_locks()
    events = await mind_store.get_recent_events(count=20)
    stream_depth = await mind_store.get_stream_depth()
    notes = await mind_store.read_handover_notes(limit=10)
    return {
        "task_counts": counts,
        "tasks": tasks,
        "active_locks": locks,
        "stream_depth": stream_depth,
        "recent_handover_notes": notes,
        "recent_events": events,
    }


@app.post("/ingest", dependencies=[Depends(verify_bearer_dep)])
async def trigger_ingest(body: IngestRequest) -> dict[str, Any]:
    return await ingestor.ingest(
        paths=body.paths,
        deleted_paths=body.deleted_paths,
        full_scan=body.full_scan,
    )


@app.get("/tasks", dependencies=[Depends(verify_bearer_dep)])
async def list_tasks(
    status_filter: str | None = None,
    parent_goal_id: str | None = None,
) -> dict[str, Any]:
    tasks = await mind_store.list_tasks(status=status_filter, parent_goal_id=parent_goal_id)
    return {"tasks": tasks}


@app.post("/tasks", dependencies=[Depends(verify_bearer_dep)])
async def create_tasks(body: CreateTasksRequest) -> dict[str, Any]:
    if body.project_summary_update:
        await mind_store.update_project_summary(body.project_summary_update)
    created = await mind_store.create_tasks(
        parent_goal_id=body.parent_goal_id,
        tasks=[t.model_dump() for t in body.tasks],
    )
    return {"created": len(created), "tasks": created}


@app.get("/tasks/{task_id}", dependencies=[Depends(verify_bearer_dep)])
async def get_task(task_id: str) -> dict[str, Any]:
    task = await mind_store.get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found.")
    notes = await mind_store.read_handover_notes(
        task_ids=list(task.get("depends_on") or []) + [task_id],
        limit=15,
    )
    return {"task": task, "related_handover_notes": notes}


@app.post("/tasks/{task_id}/claim", dependencies=[Depends(verify_bearer_dep)])
async def claim_task(task_id: str, body: ClaimTaskRequest) -> dict[str, Any]:
    try:
        task = await mind_store.claim_task(
            task_id=task_id,
            worker_id=body.worker_id,
            branch_name=body.branch_name,
        )
        return {"task": task}
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/tasks/{task_id}/resolve", dependencies=[Depends(verify_bearer_dep)])
async def resolve_task(task_id: str, body: ResolveTaskRequest) -> dict[str, Any]:
    try:
        task = await mind_store.resolve_and_requeue(
            task_id=task_id,
            updated_description=body.updated_description,
            updated_target_files=body.updated_target_files,
            reset_retry_count=body.reset_retry_count,
        )
        return {"task": task}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/project-summary", dependencies=[Depends(verify_bearer_dep)])
async def get_project_summary() -> dict[str, Any]:
    return await mind_store.get_project_summary()


@app.put("/project-summary", dependencies=[Depends(verify_bearer_dep)])
async def put_project_summary(body: ProjectSummaryUpdate) -> dict[str, Any]:
    return await mind_store.update_project_summary(body.summary_md)


@app.get("/handover-notes", dependencies=[Depends(verify_bearer_dep)])
async def list_handover_notes(limit: int = 20) -> dict[str, Any]:
    notes = await mind_store.read_handover_notes(limit=max(1, min(limit, 50)))
    return {"handover_notes": notes}


@app.get("/repo/tree", dependencies=[Depends(verify_bearer_dep)])
async def get_repo_tree() -> dict[str, Any]:
    files = list_repo_files(settings.repo_path)
    return {"file_count": len(files), "files": files}


@app.get("/repo/diffs", dependencies=[Depends(verify_bearer_dep)])
async def get_repo_diffs() -> dict[str, Any]:
    return await collect_branch_diffs(settings.repo_path, settings.target_main_branch)


@app.post("/repo/merge", dependencies=[Depends(verify_bearer_dep)])
async def post_repo_merge(body: MergeRequest) -> dict[str, Any]:
    try:
        merged = await merge_branches_to_main(
            settings.repo_path,
            settings.target_main_branch,
            body.branches,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    ingest_result = await ingestor.ingest(full_scan=False)
    return {"merge": merged, "ingest": ingest_result}


app.mount("/mcp", mcp_asgi_app)
