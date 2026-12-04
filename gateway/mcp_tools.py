"""FastMCP Streamable HTTP tool server exposed at /mcp by the Gateway."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mcp.server.fastmcp import FastMCP

from gateway.config import Settings
from gateway.mind import MindStore
from gateway.retrieval import HybridRetriever
from gateway.workspace import resolve_safe_path, resolve_workspace_root, run_verification


@dataclass
class GatewayRuntime:
    """Shared runtime dependencies injected into MCP tools and REST routes."""

    settings: Settings
    mind: MindStore
    retriever: HybridRetriever


def create_mcp_server(runtime: GatewayRuntime) -> FastMCP:
    """Create FastMCP instance registering all worker engineering tools."""
    mcp = FastMCP(
        name="local-agent-swarm-gateway",
        stateless_http=False,
        streamable_http_path="/",
    )

    @mcp.tool()
    async def search_code(query: str, top_k: int = 5) -> dict[str, Any]:
        """Hybrid search (Dense + BM25 RRF -> Reranker) returning top-k code chunks."""
        bounded_k = max(1, min(top_k, 5))
        chunks = await runtime.retriever.search(query=query, top_k=bounded_k)
        return {"query": query, "count": len(chunks), "chunks": chunks}

    @mcp.tool()
    async def read_file(
        file_path: str,
        worktree_name: str | None = None,
        start_line: int = 1,
        end_line: int = 400,
    ) -> dict[str, Any]:
        """Read a file safely from the isolated worktree (or main repo if omitted)."""
        root = resolve_workspace_root(
            runtime.settings.repo_path,
            runtime.settings.worktrees_dir,
            worktree_name,
        )
        target = resolve_safe_path(root, file_path)
        if not target.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        s = max(1, start_line)
        e = min(len(lines), max(s, end_line))
        numbered = [f"{idx}: {lines[idx - 1]}" for idx in range(s, e + 1)]
        return {
            "file_path": file_path,
            "total_lines": len(lines),
            "start_line": s,
            "end_line": e,
            "content": "\n".join(numbered),
        }

    @mcp.tool()
    async def write_file(
        file_path: str,
        content: str,
        worktree_name: str,
    ) -> dict[str, Any]:
        """Write or overwrite a file strictly inside a worker's isolated git worktree."""
        if not worktree_name or not worktree_name.strip():
            raise ValueError("worktree_name is required for write_file.")
        root = resolve_workspace_root(
            runtime.settings.repo_path,
            runtime.settings.worktrees_dir,
            worktree_name,
        )
        target = resolve_safe_path(root, file_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {
            "status": "written",
            "file_path": file_path,
            "bytes": len(content.encode("utf-8")),
            "worktree_name": worktree_name,
        }

    @mcp.tool()
    async def run_tests(worktree_name: str) -> dict[str, Any]:
        """Run ruff check and pytest inside the worker's isolated git worktree."""
        if not worktree_name or not worktree_name.strip():
            raise ValueError("worktree_name is required for run_tests.")
        root = resolve_workspace_root(
            runtime.settings.repo_path,
            runtime.settings.worktrees_dir,
            worktree_name,
        )
        return await run_verification(root)

    @mcp.tool()
    async def read_mind_notes(
        task_ids: list[str] | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        """Read concise structured handover notes and project summary from the Shared Mind."""
        notes = await runtime.mind.read_handover_notes(
            task_ids=task_ids,
            limit=max(1, min(limit, 30)),
        )
        summary = await runtime.mind.get_project_summary()
        return {"project_summary": summary, "handover_notes": notes}

    @mcp.tool()
    async def complete_task(
        task_id: str,
        worker_id: str,
        changed_files: list[str],
        summary_md: str,
        test_status: str,
        branch_name: str | None = None,
    ) -> dict[str, Any]:
        """Mark task DONE, persist <=10-line handover note, and promote dependent tasks."""
        return await runtime.mind.complete_task(
            task_id=task_id,
            worker_id=worker_id,
            changed_files=changed_files,
            summary_md=summary_md,
            test_status=test_status,
            branch_name=branch_name,
        )

    @mcp.tool()
    async def escalate_blocked(
        task_id: str,
        worker_id: str,
        error_summary: str,
        retry_count: int = 3,
    ) -> dict[str, Any]:
        """Escalate a failing task to BLOCKED for Gemini Cloud Orchestrator intervention."""
        return await runtime.mind.escalate_blocked(
            task_id=task_id,
            worker_id=worker_id,
            error_summary=error_summary,
            retry_count=retry_count,
        )

    return mcp
