"""Autonomous local worker loop for local-agent-swarm.

Constraints enforced by design:
- Zero Postgres or Qdrant credentials or drivers.
- Communicates solely with Redis (tasks:ready + file locks), Gateway (/mcp + REST),
  and INFERENCE_BASE_URL (host LLM completions).
- Prefix-Cache Friendly message ordering:
    [0] Static System Prompt (prompts/worker_shared_prefix.md)
    [1] Shared Project Architecture Summary (cached per sprint/goal)
    [2] Dynamic Task Payload (task card + handover notes + top-5 reranked RAG chunks)
- Complete context hygiene: resets conversation history immediately after completion/escalation.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import socket
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import redis.asyncio as aioredis
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from shared.inference_client import InferenceClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("swarm.worker")

READY_STREAM = "tasks:ready"
WORKER_GROUP = "swarm-workers"
LOCK_TTL_SECONDS = 600
MAX_FIX_ATTEMPTS = 3

_UNLOCK_LUA = """
if redis.call("GET", KEYS[1]) == ARGV[1] then
    return redis.call("DEL", KEYS[1])
else
    return 0
end
"""


@dataclass(frozen=True)
class WorkerConfig:
    """Runtime settings for a worker container."""

    worker_id: str
    gateway_url: str
    gateway_api_key: str
    redis_url: str
    inference_base_url: str
    inference_api_key: str
    worker_model: str
    max_tokens: int
    max_tool_turns: int
    inference_timeout_seconds: float
    prompts_dir: Path
    repo_path: Path
    worktrees_dir: Path
    main_branch: str

    @classmethod
    def from_env(cls) -> WorkerConfig:
        raw_id = os.getenv("WORKER_ID") or f"worker-{socket.gethostname()}"
        worker_id = re.sub(r"[^a-zA-Z0-9_.-]+", "-", raw_id)[:40]
        return cls(
            worker_id=worker_id,
            gateway_url=os.getenv("GATEWAY_URL", "http://rag-gateway:8080").rstrip("/"),
            gateway_api_key=os.getenv("GATEWAY_API_KEY", "change-me-gateway-token"),
            redis_url=os.getenv("REDIS_URL", "redis://event-bus:6379/0"),
            inference_base_url=os.getenv(
                "INFERENCE_BASE_URL", "http://host.docker.internal:8000/v1"
            ).rstrip("/"),
            inference_api_key=os.getenv("INFERENCE_API_KEY", "local-no-key-required"),
            worker_model=os.getenv("WORKER_MODEL", "Qwen4-35B-A3B"),
            max_tokens=int(os.getenv("WORKER_MAX_TOKENS", "6144")),
            max_tool_turns=int(os.getenv("WORKER_MAX_TOOL_TURNS", "14")),
            inference_timeout_seconds=float(os.getenv("INFERENCE_TIMEOUT_SECONDS", "120")),
            prompts_dir=Path(os.getenv("PROMPTS_DIR", "/app/prompts")),
            repo_path=Path(os.getenv("REPO_PATH", "/workspace/repo")),
            worktrees_dir=Path(os.getenv("WORKTREES_DIR", "/workspace/worktrees")),
            main_branch=os.getenv("TARGET_MAIN_BRANCH", "main"),
        )


class PromptAssembler:
    """Strictly builds Prefix-Cache friendly prompt arrays [Static -> Summary -> Dynamic]."""

    def __init__(self, static_system_prompt: str, handover_template: str) -> None:
        self.static_system_prompt = static_system_prompt
        self.handover_template = handover_template
        self._summary_cache: dict[str, str] = {}

    def get_cached_summary(self, sprint_id: str) -> str | None:
        return self._summary_cache.get(sprint_id)

    def set_cached_summary(self, sprint_id: str, summary_md: str) -> None:
        self._summary_cache[sprint_id] = summary_md

    def build_initial_messages(
        self,
        *,
        project_summary_md: str,
        task: dict[str, Any],
        worktree_name: str,
        branch_name: str,
        handover_notes: list[dict[str, Any]],
        rag_chunks: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Return messages strictly ordered for host KV prefix caching."""
        notes_text = _format_handover_notes(handover_notes)
        chunks_text = _format_rag_chunks(rag_chunks)

        dynamic_payload = (
            f"## Assigned Task Card\n"
            f"- Task ID: `{task['id']}`\n"
            f"- Title: {task['title']}\n"
            f"- Worktree Name: `{worktree_name}` (always pass this to read_file/write_file/run_tests)\n"
            f"- Branch: `{branch_name}`\n"
            f"- Target Files: {json.dumps(task.get('target_files') or [])}\n"
            f"- Dependencies: {json.dumps(task.get('depends_on') or [])}\n\n"
            f"### Requirements\n{task['description']}\n\n"
            f"### Handover Notes From Dependencies\n{notes_text}\n\n"
            f"### Top-5 Reranked Code Context\n{chunks_text}\n\n"
            f"### Required Handover Format (<=10 non-empty lines)\n{self.handover_template}\n"
        )

        # STRICT ORDER:
        # [0] Static System Prompt (byte-for-byte identical across all workers)
        # [1] Shared Project Architecture Summary (fetched once per sprint)
        # [2] Dynamic Task Payload
        return [
            {"role": "system", "content": self.static_system_prompt},
            {
                "role": "system",
                "content": f"# Shared Project Architecture Summary\n{project_summary_md}",
            },
            {"role": "user", "content": dynamic_payload},
        ]


def _format_handover_notes(notes: list[dict[str, Any]]) -> str:
    if not notes:
        return "_None (root task)._"
    blocks = []
    for note in notes:
        blocks.append(
            f"**{note.get('task_id')}** (status={note.get('test_status')}, "
            f"files={note.get('changed_files')}):\n{note.get('summary_md')}"
        )
    return "\n\n".join(blocks)


def _format_rag_chunks(chunks: list[dict[str, Any]]) -> str:
    if not chunks:
        return "_No pre-indexed chunks matched; use `search_code` and `read_file`._"
    blocks = []
    for i, c in enumerate(chunks, start=1):
        blocks.append(
            f"[{i}] `{c.get('file_path')}` L{c.get('start_line')}-{c.get('end_line')} "
            f"(rerank={c.get('rerank_score')}):\n```\n{c.get('content', '')}\n```"
        )
    return "\n\n".join(blocks)


def _tool_definitions() -> list[dict[str, Any]]:
    """OpenAI function-calling schemas mirroring the Gateway MCP tools."""
    return [
        {
            "type": "function",
            "function": {
                "name": "search_code",
                "description": "Search codebase via hybrid RAG (Dense + BM25 + Reranker).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "top_k": {"type": "integer", "default": 5},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read lines from a file inside your isolated git worktree.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string"},
                        "worktree_name": {"type": "string"},
                        "start_line": {"type": "integer", "default": 1},
                        "end_line": {"type": "integer", "default": 400},
                    },
                    "required": ["file_path", "worktree_name"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Write updated full file contents inside your isolated git worktree.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string"},
                        "content": {"type": "string"},
                        "worktree_name": {"type": "string"},
                    },
                    "required": ["file_path", "content", "worktree_name"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_tests",
                "description": "Run ruff check and pytest inside your isolated git worktree.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "worktree_name": {"type": "string"},
                    },
                    "required": ["worktree_name"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_mind_notes",
                "description": "Read concise handover notes and project summary from Shared Mind.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "task_ids": {"type": "array", "items": {"type": "string"}},
                        "limit": {"type": "integer", "default": 10},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "complete_task",
                "description": "Complete task after passing tests with a <=10-line handover note.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "task_id": {"type": "string"},
                        "worker_id": {"type": "string"},
                        "changed_files": {"type": "array", "items": {"type": "string"}},
                        "summary_md": {"type": "string"},
                        "test_status": {"type": "string"},
                        "branch_name": {"type": "string"},
                    },
                    "required": [
                        "task_id",
                        "worker_id",
                        "changed_files",
                        "summary_md",
                        "test_status",
                    ],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "escalate_blocked",
                "description": "Escalate task to BLOCKED after 3 failed test/fix attempts.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "task_id": {"type": "string"},
                        "worker_id": {"type": "string"},
                        "error_summary": {"type": "string"},
                        "retry_count": {"type": "integer", "default": 3},
                    },
                    "required": ["task_id", "worker_id", "error_summary"],
                },
            },
        },
    ]


async def _run_git(args: list[str], cwd: Path) -> tuple[int, str]:
    proc = await asyncio.create_subprocess_exec(
        "git",
        *args,
        cwd=str(cwd),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    out, _ = await proc.communicate()
    return int(proc.returncode or 0), out.decode("utf-8", errors="replace")


async def ensure_git_repo_initialized(repo_path: Path, main_branch: str) -> None:
    """Ensure target repo has git initialized and at least one commit for worktrees."""
    git_dir = repo_path / ".git"
    if not git_dir.exists():
        await _run_git(["init", "-b", main_branch], cwd=repo_path)
        await _run_git(["config", "user.name", "local-agent-swarm"], cwd=repo_path)
        await _run_git(["config", "user.email", "swarm@local.invalid"], cwd=repo_path)
        await _run_git(["add", "."], cwd=repo_path)
        await _run_git(["commit", "-m", "chore: initial baseline"], cwd=repo_path)


async def prepare_worktree(
    repo_path: Path,
    worktrees_dir: Path,
    worker_id: str,
    task_id: str,
    main_branch: str,
) -> tuple[str, str, Path]:
    """Create isolated git worktree branch agent/<worker_id>/<task_id>."""
    await ensure_git_repo_initialized(repo_path, main_branch)
    worktrees_dir.mkdir(parents=True, exist_ok=True)
    await _run_git(["worktree", "prune"], cwd=repo_path)

    safe_task = re.sub(r"[^a-zA-Z0-9_.-]+", "-", task_id)
    worktree_name = f"{worker_id}_{safe_task}"
    branch_name = f"agent/{worker_id}/{safe_task}"
    wt_path = (worktrees_dir / worktree_name).resolve()

    if wt_path.exists():
        await _run_git(["worktree", "remove", "--force", str(wt_path)], cwd=repo_path)

    # Check if branch exists already
    code, _ = await _run_git(["rev-parse", "--verify", branch_name], cwd=repo_path)
    if code == 0:
        add_code, add_out = await _run_git(
            ["worktree", "add", str(wt_path), branch_name], cwd=repo_path
        )
    else:
        add_code, add_out = await _run_git(
            ["worktree", "add", "-b", branch_name, str(wt_path), main_branch],
            cwd=repo_path,
        )
    if add_code != 0:
        raise RuntimeError(f"Failed creating worktree {wt_path}: {add_out}")

    await _run_git(["config", "user.name", worker_id], cwd=wt_path)
    await _run_git(["config", "user.email", f"{worker_id}@local.invalid"], cwd=wt_path)
    return worktree_name, branch_name, wt_path


async def commit_worktree(wt_path: Path, task_id: str, title: str) -> list[str]:
    """Stage and commit changes inside the isolated worktree branch."""
    _, status_out = await _run_git(["status", "--porcelain"], cwd=wt_path)
    changed = [
        line[3:].strip().split(" -> ")[-1]
        for line in status_out.splitlines()
        if line.strip()
    ]
    if not changed:
        return []
    await _run_git(["add", "-A"], cwd=wt_path)
    code, out = await _run_git(["commit", "-m", f"{task_id}: {title}"], cwd=wt_path)
    if code != 0 and "nothing to commit" not in out.lower():
        raise RuntimeError(f"git commit failed in {wt_path}: {out}")
    return changed


class SwarmWorker:
    """Consumes tasks from Redis Streams and runs bounded MCP + LLM execution loops."""

    def __init__(self, config: WorkerConfig) -> None:
        self.cfg = config
        static_prompt = (config.prompts_dir / "worker_shared_prefix.md").read_text(encoding="utf-8")
        handover_tpl = (config.prompts_dir / "handover_template.md").read_text(encoding="utf-8")
        self.assembler = PromptAssembler(static_prompt, handover_tpl)
        self.redis = aioredis.from_url(config.redis_url, decode_responses=True)
        self.http = httpx.AsyncClient(
            base_url=config.gateway_url,
            headers={"Authorization": f"Bearer {config.gateway_api_key}"},
            timeout=httpx.Timeout(60.0, connect=10.0),
        )
        self.inference = InferenceClient(
            base_url=config.inference_base_url,
            api_key=config.inference_api_key,
            timeout_seconds=config.inference_timeout_seconds,
        )

    async def close(self) -> None:
        await self.inference.aclose()
        await self.http.aclose()
        await self.redis.aclose()

    async def acquire_locks(self, file_paths: list[str]) -> list[str] | None:
        normalized = sorted({re.sub(r"^\./+", "", p.strip()) for p in file_paths if p.strip()})
        acquired: list[str] = []
        for path in normalized:
            key = f"lock:{path}"
            ok = await self.redis.set(key, self.cfg.worker_id, nx=True, ex=LOCK_TTL_SECONDS)
            if not ok:
                owner = await self.redis.get(key)
                if owner == self.cfg.worker_id:
                    await self.redis.expire(key, LOCK_TTL_SECONDS)
                    continue
                for lock_key in acquired:
                    await self.redis.eval(_UNLOCK_LUA, 1, lock_key, self.cfg.worker_id)
                return None
            acquired.append(key)
        return normalized

    async def release_locks(self, file_paths: list[str]) -> None:
        for path in file_paths:
            clean = re.sub(r"^\./+", "", path.strip())
            if clean:
                await self.redis.eval(_UNLOCK_LUA, 1, f"lock:{clean}", self.cfg.worker_id)

    async def ensure_consumer_group(self) -> None:
        while True:
            try:
                await self.redis.xgroup_create(
                    name=READY_STREAM,
                    groupname=WORKER_GROUP,
                    id="0",
                    mkstream=True,
                )
                return
            except aioredis.ResponseError as exc:
                if "BUSYGROUP" in str(exc):
                    return
                logger.warning("Waiting for Redis consumer group setup: %s", exc)
                await asyncio.sleep(2)
            except Exception as exc:
                logger.warning("Redis connection retry: %s", exc)
                await asyncio.sleep(2)

    async def run_forever(self) -> None:
        await self.ensure_consumer_group()
        logger.info("Worker %s listening on stream %s", self.cfg.worker_id, READY_STREAM)

        while True:
            try:
                batches = await self.redis.xreadgroup(
                    groupname=WORKER_GROUP,
                    consumername=self.cfg.worker_id,
                    streams={READY_STREAM: ">"},
                    count=1,
                    block=5000,
                )
                if not batches:
                    continue
                for _, entries in batches:
                    for msg_id, fields in entries:
                        await self._handle_stream_entry(msg_id, fields)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("Worker loop error: %s", exc)
                await asyncio.sleep(3)

    async def _handle_stream_entry(self, msg_id: str, fields: dict[str, str]) -> None:
        task_id = fields.get("task_id", "")
        if not task_id:
            await self.redis.xack(READY_STREAM, WORKER_GROUP, msg_id)
            return

        resp = await self.http.get(f"/tasks/{task_id}")
        if resp.status_code != 200:
            logger.warning("Task %s unavailable (%s); acking.", task_id, resp.status_code)
            await self.redis.xack(READY_STREAM, WORKER_GROUP, msg_id)
            return

        payload = resp.json()
        task = payload["task"]
        related_notes = payload.get("related_handover_notes") or []
        if task.get("status") not in {"READY", "IN_PROGRESS"}:
            await self.redis.xack(READY_STREAM, WORKER_GROUP, msg_id)
            return

        target_files = list(task.get("target_files") or [])
        locked_files = await self.acquire_locks(target_files)
        if locked_files is None:
            logger.info(
                "Lock contention for task %s (%s); re-queueing with backoff.",
                task_id,
                target_files,
            )
            await self.redis.xack(READY_STREAM, WORKER_GROUP, msg_id)
            await asyncio.sleep(2.5)
            await self.redis.xadd(
                READY_STREAM,
                {"task_id": task_id, "parent_goal_id": task.get("parent_goal_id", "")},
            )
            return

        # Conversation history lives strictly within this task scope and is wiped in finally.
        messages: list[dict[str, Any]] = []
        try:
            worktree_name, branch_name, wt_path = await prepare_worktree(
                self.cfg.repo_path,
                self.cfg.worktrees_dir,
                self.cfg.worker_id,
                task_id,
                self.cfg.main_branch,
            )
            claim_resp = await self.http.post(
                f"/tasks/{task_id}/claim",
                json={"worker_id": self.cfg.worker_id, "branch_name": branch_name},
            )
            if claim_resp.status_code == 409:
                await self.redis.xack(READY_STREAM, WORKER_GROUP, msg_id)
                return
            claim_resp.raise_for_status()

            sprint_id = str(task.get("parent_goal_id") or "default")
            summary_md = self.assembler.get_cached_summary(sprint_id)
            if summary_md is None:
                sum_resp = await self.http.get("/project-summary")
                sum_resp.raise_for_status()
                summary_md = str(sum_resp.json().get("summary_md") or "")
                self.assembler.set_cached_summary(sprint_id, summary_md)

            await self._execute_task_with_mcp(
                task=task,
                related_notes=related_notes,
                summary_md=summary_md,
                worktree_name=worktree_name,
                branch_name=branch_name,
                wt_path=wt_path,
                messages=messages,
            )
            await self.redis.xack(READY_STREAM, WORKER_GROUP, msg_id)
        finally:
            await self.release_locks(locked_files)
            # Context Hygiene: zero residual conversation history between tasks.
            messages.clear()

    async def _execute_task_with_mcp(
        self,
        *,
        task: dict[str, Any],
        related_notes: list[dict[str, Any]],
        summary_md: str,
        worktree_name: str,
        branch_name: str,
        wt_path: Path,
        messages: list[dict[str, Any]],
    ) -> None:
        mcp_url = f"{self.cfg.gateway_url}/mcp"
        headers = {"Authorization": f"Bearer {self.cfg.gateway_api_key}"}

        async with streamablehttp_client(mcp_url, headers=headers) as (read_stream, write_stream, _):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()

                # Prefetch top-5 reranked RAG chunks for the task payload
                rag_res = await _call_mcp_tool(
                    session,
                    "search_code",
                    {"query": f"{task['title']} {task['description']}", "top_k": 5},
                )
                rag_chunks = list(rag_res.get("chunks") or [])

                messages.extend(
                    self.assembler.build_initial_messages(
                        project_summary_md=summary_md,
                        task=task,
                        worktree_name=worktree_name,
                        branch_name=branch_name,
                        handover_notes=related_notes,
                        rag_chunks=rag_chunks,
                    )
                )

                tools = _tool_definitions()
                failed_attempts = 0
                last_test_passed = False
                last_error_tail = ""
                task_finished = False

                for _turn in range(self.cfg.max_tool_turns):
                    completion = await self.inference.chat_completions(
                        model=self.cfg.worker_model,
                        messages=messages,
                        tools=tools,
                        temperature=0.1,
                        max_tokens=self.cfg.max_tokens,
                    )
                    choice = (completion.get("choices") or [{}])[0]
                    assistant_msg = choice.get("message") or {}
                    messages.append(assistant_msg)

                    tool_calls = assistant_msg.get("tool_calls") or []
                    if not tool_calls:
                        # Force deterministic verification if model stopped without running tests
                        if not last_test_passed:
                            test_res = await _call_mcp_tool(
                                session, "run_tests", {"worktree_name": worktree_name}
                            )
                            last_test_passed = bool(test_res.get("passed"))
                            last_error_tail = str(test_res.get("tail_output") or "")
                            if not last_test_passed:
                                failed_attempts += 1
                                if failed_attempts >= MAX_FIX_ATTEMPTS:
                                    break
                                messages.append(
                                    {
                                        "role": "user",
                                        "content": (
                                            f"Verification failed (attempt {failed_attempts}/{MAX_FIX_ATTEMPTS}). "
                                            f"Last 50 lines:\n```\n{last_error_tail}\n```\n"
                                            "Fix the root cause and call run_tests again."
                                        ),
                                    }
                                )
                                continue
                        break

                    for tc in tool_calls:
                        fn_info = tc.get("function") or {}
                        tool_name = str(fn_info.get("name") or "")
                        raw_args = fn_info.get("arguments") or "{}"
                        try:
                            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                        except json.JSONDecodeError:
                            args = {}

                        if tool_name in {"read_file", "write_file", "run_tests"}:
                            args["worktree_name"] = worktree_name

                        if tool_name == "complete_task":
                            if not last_test_passed:
                                verify = await _call_mcp_tool(
                                    session, "run_tests", {"worktree_name": worktree_name}
                                )
                                last_test_passed = bool(verify.get("passed"))
                                last_error_tail = str(verify.get("tail_output") or "")
                                if not last_test_passed:
                                    failed_attempts += 1
                                    tool_output: dict[str, Any] = {
                                        "error": "Cannot complete_task before run_tests passes.",
                                        "tail_output": last_error_tail,
                                    }
                                    messages.append(
                                        {
                                            "role": "tool",
                                            "tool_call_id": tc.get("id", tool_name),
                                            "content": json.dumps(tool_output),
                                        }
                                    )
                                    continue

                            changed = await commit_worktree(wt_path, task["id"], task["title"])
                            args["task_id"] = task["id"]
                            args["worker_id"] = self.cfg.worker_id
                            args["branch_name"] = branch_name
                            args["changed_files"] = args.get("changed_files") or changed
                            tool_output = await _call_mcp_tool(session, "complete_task", args)
                            task_finished = True
                        elif tool_name == "escalate_blocked":
                            args["task_id"] = task["id"]
                            args["worker_id"] = self.cfg.worker_id
                            args["retry_count"] = max(failed_attempts, 1)
                            tool_output = await _call_mcp_tool(session, "escalate_blocked", args)
                            task_finished = True
                        else:
                            tool_output = await _call_mcp_tool(session, tool_name, args)
                            if tool_name == "run_tests":
                                last_test_passed = bool(tool_output.get("passed"))
                                last_error_tail = str(tool_output.get("tail_output") or "")
                                if not last_test_passed:
                                    failed_attempts += 1
                                    tool_output = {
                                        "passed": False,
                                        "attempt": failed_attempts,
                                        "max_attempts": MAX_FIX_ATTEMPTS,
                                        "tail_output": last_error_tail,
                                    }

                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.get("id", tool_name),
                                "content": json.dumps(tool_output),
                            }
                        )

                    if task_finished or failed_attempts >= MAX_FIX_ATTEMPTS:
                        break

                if not task_finished:
                    if last_test_passed:
                        changed = await commit_worktree(wt_path, task["id"], task["title"])
                        summary = (
                            f"- Changed Files: `{', '.join(changed) or 'none'}`\n"
                            f"- Interfaces/Contracts Added: Updated per {task['title']}\n"
                            f"- Env/Config Impact: none\n"
                            f"- Verification Result: ruff check + pytest passed"
                        )
                        await _call_mcp_tool(
                            session,
                            "complete_task",
                            {
                                "task_id": task["id"],
                                "worker_id": self.cfg.worker_id,
                                "changed_files": changed,
                                "summary_md": summary,
                                "test_status": "PASSED",
                                "branch_name": branch_name,
                            },
                        )
                    else:
                        await _call_mcp_tool(
                            session,
                            "escalate_blocked",
                            {
                                "task_id": task["id"],
                                "worker_id": self.cfg.worker_id,
                                "error_summary": last_error_tail
                                or "Worker exhausted tool turns without passing verification.",
                                "retry_count": max(failed_attempts, MAX_FIX_ATTEMPTS),
                            },
                        )


async def _call_mcp_tool(
    session: ClientSession,
    name: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    result = await session.call_tool(name, arguments)
    if getattr(result, "structuredContent", None):
        return dict(result.structuredContent)
    texts = [
        getattr(block, "text", "")
        for block in (result.content or [])
        if getattr(block, "text", None)
    ]
    joined = "\n".join(texts).strip()
    if not joined:
        return {"ok": not bool(getattr(result, "isError", False))}
    try:
        parsed = json.loads(joined)
        return parsed if isinstance(parsed, dict) else {"result": parsed}
    except json.JSONDecodeError:
        return {"text": joined, "is_error": bool(getattr(result, "isError", False))}


async def main() -> None:
    cfg = WorkerConfig.from_env()
    worker = SwarmWorker(cfg)
    try:
        await worker.run_forever()
    finally:
        await worker.close()


if __name__ == "__main__":
    asyncio.run(main())
