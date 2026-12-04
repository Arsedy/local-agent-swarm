"""Shared Mind CRUD, DAG promotion, Redis Streams, and distributed file locks."""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any

import asyncpg
import redis.asyncio as aioredis

READY_STREAM = "tasks:ready"
EVENTS_STREAM = "tasks:events"
WORKER_GROUP = "swarm-workers"
LOCK_TTL_SECONDS = 600

_UNLOCK_LUA = """
if redis.call("GET", KEYS[1]) == ARGV[1] then
    return redis.call("DEL", KEYS[1])
else
    return 0
end
"""


def _serialize_row(record: asyncpg.Record) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in dict(record).items():
        if isinstance(val, datetime):
            out[key] = val.isoformat()
        else:
            out[key] = val
    return out


def validate_handover_note(summary_md: str) -> str:
    """Enforce concise handover notes (<=10 non-empty lines, <=2000 chars)."""
    cleaned = summary_md.strip()
    if not cleaned:
        raise ValueError("Handover summary_md cannot be empty.")
    lines = [line for line in cleaned.splitlines() if line.strip()]
    if len(lines) > 10:
        raise ValueError(
            f"Handover note must be <= 10 non-empty lines (received {len(lines)} lines)."
        )
    if len(cleaned) > 2000:
        raise ValueError("Handover note exceeds 2000 characters.")
    return "\n".join(lines)


class MindStore:
    """Coordinates PostgreSQL Shared Mind state and Redis Streams/Locks."""

    def __init__(self, database_url: str, redis_url: str) -> None:
        self.database_url = database_url
        self.redis_url = redis_url
        self.pool: asyncpg.Pool | None = None
        self.redis: aioredis.Redis | None = None

    async def startup(self) -> None:
        """Initialize Postgres pool, Redis client, and Redis consumer group."""
        self.pool = await asyncpg.create_pool(self.database_url, min_size=2, max_size=12)
        self.redis = aioredis.from_url(self.redis_url, decode_responses=True)
        await self.redis.ping()
        try:
            await self.redis.xgroup_create(
                name=READY_STREAM,
                groupname=WORKER_GROUP,
                id="0",
                mkstream=True,
            )
        except aioredis.ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    async def shutdown(self) -> None:
        """Close Postgres and Redis connections."""
        if self.redis is not None:
            await self.redis.aclose()
        if self.pool is not None:
            await self.pool.close()

    def _require_pool(self) -> asyncpg.Pool:
        if self.pool is None:
            raise RuntimeError("MindStore Postgres pool is not initialized.")
        return self.pool

    def _require_redis(self) -> aioredis.Redis:
        if self.redis is None:
            raise RuntimeError("MindStore Redis client is not initialized.")
        return self.redis

    # ------------------------------------------------------------------
    # Project Summary
    # ------------------------------------------------------------------

    async def get_project_summary(self) -> dict[str, Any]:
        pool = self._require_pool()
        row = await pool.fetchrow(
            "SELECT id, summary_md, updated_at FROM project_summary WHERE id = 1"
        )
        if row is None:
            return {"id": 1, "summary_md": "", "updated_at": None}
        return _serialize_row(row)

    async def update_project_summary(self, summary_md: str) -> dict[str, Any]:
        pool = self._require_pool()
        row = await pool.fetchrow(
            """
            INSERT INTO project_summary (id, summary_md)
            VALUES (1, $1)
            ON CONFLICT (id) DO UPDATE
            SET summary_md = EXCLUDED.summary_md
            RETURNING id, summary_md, updated_at
            """,
            summary_md.strip(),
        )
        assert row is not None
        return _serialize_row(row)

    # ------------------------------------------------------------------
    # Tasks & DAG Promotion
    # ------------------------------------------------------------------

    async def create_tasks(
        self,
        parent_goal_id: str,
        tasks: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Insert a task DAG and push root tasks (depends_on == []) to tasks:ready."""
        pool = self._require_pool()
        created: list[dict[str, Any]] = []
        ready_to_enqueue: list[dict[str, Any]] = []

        async with pool.acquire() as conn:
            async with conn.transaction():
                for item in tasks:
                    deps = list(item.get("depends_on") or [])
                    initial_status = "READY" if not deps else "TODO"
                    row = await conn.fetchrow(
                        """
                        INSERT INTO tasks (
                            id, parent_goal_id, title, description,
                            target_files, depends_on, status
                        )
                        VALUES ($1, $2, $3, $4, $5::text[], $6::text[], $7::task_status)
                        ON CONFLICT (id) DO UPDATE SET
                            parent_goal_id = EXCLUDED.parent_goal_id,
                            title = EXCLUDED.title,
                            description = EXCLUDED.description,
                            target_files = EXCLUDED.target_files,
                            depends_on = EXCLUDED.depends_on,
                            status = EXCLUDED.status,
                            assigned_worker = NULL,
                            retry_count = 0,
                            branch_name = NULL,
                            error_summary = NULL
                        RETURNING *
                        """,
                        item["id"],
                        parent_goal_id,
                        item["title"],
                        item["description"],
                        list(item.get("target_files") or []),
                        deps,
                        initial_status,
                    )
                    assert row is not None
                    serialized = _serialize_row(row)
                    created.append(serialized)
                    if initial_status == "READY":
                        ready_to_enqueue.append(serialized)

        for task in ready_to_enqueue:
            await self.push_ready_task(task["id"], task["parent_goal_id"])
            await self.emit_event("task_ready", {"task_id": task["id"], "goal": parent_goal_id})

        return created

    async def list_tasks(
        self,
        *,
        status: str | None = None,
        parent_goal_id: str | None = None,
    ) -> list[dict[str, Any]]:
        pool = self._require_pool()
        clauses: list[str] = []
        params: list[Any] = []
        if status:
            params.append(status)
            clauses.append(f"status = ${len(params)}::task_status")
        if parent_goal_id:
            params.append(parent_goal_id)
            clauses.append(f"parent_goal_id = ${len(params)}")
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = await pool.fetch(
            f"SELECT * FROM tasks {where_sql} ORDER BY created_at ASC, id ASC",
            *params,
        )
        return [_serialize_row(r) for r in rows]

    async def get_task(self, task_id: str) -> dict[str, Any] | None:
        pool = self._require_pool()
        row = await pool.fetchrow("SELECT * FROM tasks WHERE id = $1", task_id)
        return _serialize_row(row) if row else None

    async def claim_task(self, task_id: str, worker_id: str, branch_name: str) -> dict[str, Any]:
        """Transition a READY task to IN_PROGRESS for the claiming worker."""
        pool = self._require_pool()
        row = await pool.fetchrow(
            """
            UPDATE tasks
            SET status = 'IN_PROGRESS',
                assigned_worker = $2,
                branch_name = $3
            WHERE id = $1 AND status IN ('READY', 'IN_PROGRESS')
            RETURNING *
            """,
            task_id,
            worker_id,
            branch_name,
        )
        if row is None:
            raise ValueError(f"Task {task_id} is not claimable (missing or not READY).")
        await self.emit_event(
            "task_claimed",
            {"task_id": task_id, "worker_id": worker_id, "branch_name": branch_name},
        )
        return _serialize_row(row)

    async def complete_task(
        self,
        *,
        task_id: str,
        worker_id: str,
        changed_files: list[str],
        summary_md: str,
        test_status: str,
        branch_name: str | None = None,
    ) -> dict[str, Any]:
        """Mark task DONE, store handover note, and promote newly unblocked TODO tasks."""
        cleaned_summary = validate_handover_note(summary_md)
        pool = self._require_pool()
        promoted: list[dict[str, Any]] = []

        async with pool.acquire() as conn:
            async with conn.transaction():
                task_row = await conn.fetchrow(
                    """
                    UPDATE tasks
                    SET status = 'DONE',
                        assigned_worker = $2,
                        branch_name = COALESCE($3, branch_name),
                        error_summary = NULL
                    WHERE id = $1
                    RETURNING *
                    """,
                    task_id,
                    worker_id,
                    branch_name,
                )
                if task_row is None:
                    raise ValueError(f"Task {task_id} not found.")

                note_row = await conn.fetchrow(
                    """
                    INSERT INTO handover_notes (
                        task_id, worker_id, changed_files, summary_md, test_status
                    )
                    VALUES ($1, $2, $3::text[], $4, $5)
                    RETURNING *
                    """,
                    task_id,
                    worker_id,
                    changed_files,
                    cleaned_summary,
                    test_status,
                )

                # Promote all TODO tasks whose depends_on are now ALL DONE
                promoted_rows = await conn.fetch(
                    """
                    UPDATE tasks t
                    SET status = 'READY'
                    WHERE t.status = 'TODO'
                      AND NOT EXISTS (
                          SELECT 1
                          FROM unnest(t.depends_on) AS dep_id
                          LEFT JOIN tasks dep ON dep.id = dep_id
                          WHERE dep.id IS NULL OR dep.status <> 'DONE'
                      )
                    RETURNING *
                    """
                )
                promoted = [_serialize_row(r) for r in promoted_rows]

        for dep_task in promoted:
            await self.push_ready_task(dep_task["id"], dep_task["parent_goal_id"])
            await self.emit_event(
                "task_promoted_ready",
                {"task_id": dep_task["id"], "unblocked_by": task_id},
            )

        await self.emit_event(
            "task_done",
            {"task_id": task_id, "worker_id": worker_id, "promoted": [p["id"] for p in promoted]},
        )
        return {
            "task": _serialize_row(task_row),
            "handover_note": _serialize_row(note_row) if note_row else None,
            "promoted_tasks": [p["id"] for p in promoted],
        }

    async def escalate_blocked(
        self,
        *,
        task_id: str,
        worker_id: str,
        error_summary: str,
        retry_count: int = 3,
    ) -> dict[str, Any]:
        """Mark task BLOCKED with compact error summary and emit alert event."""
        pool = self._require_pool()
        compact_error = "\n".join(error_summary.splitlines()[-50:])[:4000]
        row = await pool.fetchrow(
            """
            UPDATE tasks
            SET status = 'BLOCKED',
                assigned_worker = $2,
                retry_count = GREATEST(retry_count, $3),
                error_summary = $4
            WHERE id = $1
            RETURNING *
            """,
            task_id,
            worker_id,
            retry_count,
            compact_error,
        )
        if row is None:
            raise ValueError(f"Task {task_id} not found.")
        await self.emit_event(
            "task_blocked",
            {"task_id": task_id, "worker_id": worker_id, "error_preview": compact_error[:300]},
        )
        return _serialize_row(row)

    async def resolve_and_requeue(
        self,
        *,
        task_id: str,
        updated_description: str,
        updated_target_files: list[str] | None = None,
        reset_retry_count: bool = True,
    ) -> dict[str, Any]:
        """Apply orchestrator resolution to a BLOCKED task and re-queue to tasks:ready."""
        pool = self._require_pool()
        row = await pool.fetchrow(
            """
            UPDATE tasks
            SET status = 'READY',
                description = $2,
                target_files = COALESCE($3::text[], target_files),
                retry_count = CASE WHEN $4 THEN 0 ELSE retry_count END,
                assigned_worker = NULL,
                error_summary = NULL
            WHERE id = $1
            RETURNING *
            """,
            task_id,
            updated_description,
            updated_target_files,
            reset_retry_count,
        )
        if row is None:
            raise ValueError(f"Task {task_id} not found.")
        task = _serialize_row(row)
        await self.push_ready_task(task["id"], task["parent_goal_id"])
        await self.emit_event("task_resolved_requeued", {"task_id": task_id})
        return task

    # ------------------------------------------------------------------
    # Handover Notes & Indexed Files
    # ------------------------------------------------------------------

    async def read_handover_notes(
        self,
        *,
        task_ids: list[str] | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        pool = self._require_pool()
        if task_ids:
            rows = await pool.fetch(
                """
                SELECT * FROM handover_notes
                WHERE task_id = ANY($1::text[])
                ORDER BY created_at DESC
                LIMIT $2
                """,
                task_ids,
                limit,
            )
        else:
            rows = await pool.fetch(
                "SELECT * FROM handover_notes ORDER BY created_at DESC LIMIT $1",
                limit,
            )
        return [_serialize_row(r) for r in rows]

    async def get_indexed_file_hashes(self) -> dict[str, str]:
        pool = self._require_pool()
        rows = await pool.fetch("SELECT file_path, sha256 FROM indexed_files")
        return {str(r["file_path"]): str(r["sha256"]) for r in rows}

    async def upsert_indexed_file(self, file_path: str, sha256: str, chunk_count: int) -> None:
        pool = self._require_pool()
        await pool.execute(
            """
            INSERT INTO indexed_files (file_path, sha256, chunk_count, indexed_at)
            VALUES ($1, $2, $3, NOW())
            ON CONFLICT (file_path) DO UPDATE
            SET sha256 = EXCLUDED.sha256,
                chunk_count = EXCLUDED.chunk_count,
                indexed_at = NOW()
            """,
            file_path,
            sha256,
            chunk_count,
        )

    async def delete_indexed_file(self, file_path: str) -> None:
        pool = self._require_pool()
        await pool.execute("DELETE FROM indexed_files WHERE file_path = $1", file_path)

    # ------------------------------------------------------------------
    # Redis Streams & Distributed File Locks
    # ------------------------------------------------------------------

    async def push_ready_task(self, task_id: str, parent_goal_id: str) -> str:
        r = self._require_redis()
        return await r.xadd(
            READY_STREAM,
            {"task_id": task_id, "parent_goal_id": parent_goal_id},
        )

    async def emit_event(self, event_type: str, payload: dict[str, Any]) -> str:
        r = self._require_redis()
        return await r.xadd(
            EVENTS_STREAM,
            {"event_type": event_type, "payload": json.dumps(payload)},
            maxlen=1000,
            approximate=True,
        )

    async def acquire_file_locks(self, worker_id: str, file_paths: list[str]) -> bool:
        """Atomically acquire SET NX EX 600 locks for sorted file paths, rolling back on conflict."""
        r = self._require_redis()
        normalized = sorted({re.sub(r"^\./+", "", p.strip()) for p in file_paths if p.strip()})
        acquired: list[str] = []
        for path in normalized:
            key = f"lock:{path}"
            ok = await r.set(key, worker_id, nx=True, ex=LOCK_TTL_SECONDS)
            if not ok:
                current_owner = await r.get(key)
                if current_owner == worker_id:
                    await r.expire(key, LOCK_TTL_SECONDS)
                    continue
                for lock_key in acquired:
                    await r.eval(_UNLOCK_LUA, 1, lock_key, worker_id)
                return False
            acquired.append(key)
        return True

    async def release_file_locks(self, worker_id: str, file_paths: list[str]) -> int:
        r = self._require_redis()
        released = 0
        for path in file_paths:
            clean = re.sub(r"^\./+", "", path.strip())
            if not clean:
                continue
            res = await r.eval(_UNLOCK_LUA, 1, f"lock:{clean}", worker_id)
            released += int(res or 0)
        return released

    async def get_active_locks(self) -> dict[str, dict[str, Any]]:
        r = self._require_redis()
        locks: dict[str, dict[str, Any]] = {}
        async for key in r.scan_iter(match="lock:*", count=100):
            owner = await r.get(key)
            ttl = await r.ttl(key)
            if owner is not None:
                locks[key.removeprefix("lock:")] = {"worker_id": owner, "ttl_seconds": ttl}
        return locks

    async def get_recent_events(self, count: int = 20) -> list[dict[str, Any]]:
        r = self._require_redis()
        entries = await r.xrevrange(EVENTS_STREAM, count=count)
        results: list[dict[str, Any]] = []
        for msg_id, fields in entries:
            payload_raw = fields.get("payload", "{}")
            try:
                payload = json.loads(payload_raw)
            except json.JSONDecodeError:
                payload = {"raw": payload_raw}
            results.append(
                {
                    "id": msg_id,
                    "event_type": fields.get("event_type", "unknown"),
                    "payload": payload,
                }
            )
        return results

    async def get_stream_depth(self) -> dict[str, Any]:
        r = self._require_redis()
        ready_len = await r.xlen(READY_STREAM)
        pending_info = await r.xpending(READY_STREAM, WORKER_GROUP)
        pending_count = int(pending_info.get("pending", 0)) if isinstance(pending_info, dict) else 0
        return {"ready_stream_len": ready_len, "pending_ack_count": pending_count}
