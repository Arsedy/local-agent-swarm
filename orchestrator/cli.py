"""External PC Cloud Orchestrator CLI (`swarm`) powered by Gemini API + Gateway REST.

Run from any external workstation over LAN/Tailscale:
    swarm plan "Add JWT refresh token rotation"
    swarm watch
    swarm resolve t2-token-service
    swarm review
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
import typer
from dotenv import load_dotenv
from google import genai
from google.genai import types
from rich import box
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table

load_dotenv()

app = typer.Typer(
    name="swarm",
    help="Cloud Orchestrator CLI for local-agent-swarm.",
    no_args_is_help=True,
)
console = Console()

DEFAULT_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def _gateway_client() -> httpx.Client:
    base_url = os.getenv("GATEWAY_URL", "http://localhost:8080").rstrip("/")
    api_key = os.getenv("GATEWAY_API_KEY", "")
    if not api_key:
        console.print("[red]GATEWAY_API_KEY is not set in environment or .env.[/red]")
        raise typer.Exit(code=1)
    return httpx.Client(
        base_url=base_url,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=httpx.Timeout(120.0, connect=10.0),
    )


def _gemini_client() -> tuple[genai.Client, str]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key.startswith("replace-with"):
        console.print("[red]GEMINI_API_KEY is not configured in environment or .env.[/red]")
        raise typer.Exit(code=1)
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-pro")
    return genai.Client(api_key=api_key), model


def _load_orchestrator_prompt() -> str:
    prompts_dir = Path(os.getenv("PROMPTS_DIR", str(DEFAULT_PROMPTS_DIR)))
    prompt_path = prompts_dir / "orchestrator_system.md"
    if not prompt_path.exists():
        console.print(f"[red]Missing orchestrator prompt at {prompt_path}[/red]")
        raise typer.Exit(code=1)
    return prompt_path.read_text(encoding="utf-8")


def _parse_json_response(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    return json.loads(cleaned)


def _call_gemini_text(system_prompt: str, user_prompt: str, json_mode: bool = False) -> str:
    client, model = _gemini_client()
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=0.1,
        response_mime_type="application/json" if json_mode else "text/plain",
    )
    response = client.models.generate_content(
        model=model,
        contents=user_prompt,
        config=config,
    )
    return str(response.text or "").strip()


@app.command()
def plan(
    goal: str = typer.Argument(..., help="High-level engineering goal for the swarm."),
    goal_id: str | None = typer.Option(None, help="Optional sprint/goal identifier."),
    auto_submit: bool = typer.Option(False, "--yes", "-y", help="Submit DAG without confirmation."),
) -> None:
    """Fetch compact project summary + file tree, plan atomic DAG with Gemini, and submit."""
    system_prompt = _load_orchestrator_prompt()
    sprint_id = goal_id or f"goal-{uuid.uuid4().hex[:8]}"

    with _gateway_client() as gw:
        summary_res = gw.get("/project-summary")
        summary_res.raise_for_status()
        summary_md = summary_res.json().get("summary_md", "")

        tree_res = gw.get("/repo/tree")
        tree_res.raise_for_status()
        files = tree_res.json().get("files", [])

    user_prompt = (
        f"## Mode: Task DAG Planning\n"
        f"Goal ID: `{sprint_id}`\n"
        f"Goal: {goal}\n\n"
        f"## Current Project Architecture Summary\n{summary_md}\n\n"
        f"## Repository File Tree ({len(files)} files)\n"
        + "\n".join(f"- {f}" for f in files)
    )

    with console.status("[bold cyan]Asking Gemini Cloud Orchestrator to decompose DAG..."):
        raw = _call_gemini_text(system_prompt, user_prompt, json_mode=True)
    dag = _parse_json_response(raw)
    tasks = dag.get("tasks") or []
    if not tasks:
        console.print("[red]Gemini returned an empty task DAG.[/red]")
        raise typer.Exit(code=1)

    table = Table(title=f"Proposed Task DAG ({sprint_id})", box=box.ROUNDED)
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Title", style="white")
    table.add_column("Target Files", style="green")
    table.add_column("Depends On", style="yellow")
    for t in tasks:
        table.add_row(
            str(t["id"]),
            str(t["title"]),
            ", ".join(t.get("target_files") or []),
            ", ".join(t.get("depends_on") or []) or "-",
        )
    console.print(table)

    if not auto_submit and not typer.confirm("Submit this task DAG to rag-gateway?", default=True):
        console.print("[yellow]Aborted.[/yellow]")
        raise typer.Exit(code=0)

    with _gateway_client() as gw:
        post_res = gw.post(
            "/tasks",
            json={
                "parent_goal_id": sprint_id,
                "tasks": tasks,
                "project_summary_update": dag.get("project_summary_update"),
            },
        )
        post_res.raise_for_status()
        result = post_res.json()

    console.print(
        f"[bold green]Submitted {result['created']} tasks[/bold green] under goal `{sprint_id}`."
    )


def _render_dashboard(status_data: dict[str, Any]) -> Table:
    counts = status_data.get("task_counts") or {}
    tasks = status_data.get("tasks") or []
    locks = status_data.get("active_locks") or {}
    notes = status_data.get("recent_handover_notes") or []
    stream = status_data.get("stream_depth") or {}

    header = (
        f"TODO: {counts.get('TODO', 0)} | "
        f"READY: {counts.get('READY', 0)} | "
        f"IN_PROGRESS: {counts.get('IN_PROGRESS', 0)} | "
        f"DONE: {counts.get('DONE', 0)} | "
        f"BLOCKED: {counts.get('BLOCKED', 0)} | "
        f"Redis Stream Len: {stream.get('ready_stream_len', 0)}"
    )

    layout = Table.grid(expand=True)
    layout.add_row(Panel(header, title="local-agent-swarm Live Watch", border_style="cyan"))

    task_table = Table(title="Tasks", box=box.SIMPLE_HEAVY, expand=True)
    task_table.add_column("ID", style="cyan", no_wrap=True)
    task_table.add_column("Status", no_wrap=True)
    task_table.add_column("Worker", style="magenta")
    task_table.add_column("Branch", style="blue")
    task_table.add_column("Retries", justify="right")
    task_table.add_column("Title")

    status_styles = {
        "TODO": "dim",
        "READY": "yellow",
        "IN_PROGRESS": "bold cyan",
        "DONE": "bold green",
        "BLOCKED": "bold red",
    }
    for t in tasks:
        st = str(t.get("status", ""))
        style = status_styles.get(st, "white")
        task_table.add_row(
            str(t.get("id")),
            f"[{style}]{st}[/{style}]",
            str(t.get("assigned_worker") or "-"),
            str(t.get("branch_name") or "-"),
            str(t.get("retry_count", 0)),
            str(t.get("title")),
        )
    layout.add_row(task_table)

    if locks:
        lock_lines = [
            f"`{path}` -> [magenta]{info['worker_id']}[/magenta] (TTL {info['ttl_seconds']}s)"
            for path, info in sorted(locks.items())
        ]
        layout.add_row(Panel("\n".join(lock_lines), title="Active Redis File Locks", border_style="yellow"))

    blocked = [t for t in tasks if t.get("status") == "BLOCKED"]
    if blocked:
        alerts = [
            f"[bold red]{t['id']}[/bold red]: {(t.get('error_summary') or '').splitlines()[-1] if t.get('error_summary') else 'Blocked'}"
            for t in blocked
        ]
        layout.add_row(
            Panel(
                "\n".join(alerts) + "\nRun `swarm resolve <task_id>` to unblock.",
                title="BLOCKED Escalations",
                border_style="red",
            )
        )

    if notes:
        note_lines = [
            f"[green]{n['task_id']}[/green] ({n['worker_id']}): {n['test_status']}"
            for n in notes[:5]
        ]
        layout.add_row(Panel("\n".join(note_lines), title="Recent Handover Notes", border_style="green"))

    return layout


@app.command()
def watch(
    interval: float = typer.Option(2.0, help="Refresh interval in seconds."),
) -> None:
    """Live terminal dashboard showing workers, locks, task states, and BLOCKED alerts."""
    with _gateway_client() as gw:
        with Live(console=console, refresh_per_second=2) as live:
            while True:
                try:
                    res = gw.get("/status")
                    res.raise_for_status()
                    live.update(_render_dashboard(res.json()))
                except httpx.HTTPError as exc:
                    live.update(Panel(f"[red]Gateway poll error: {exc}[/red]", title="Error"))
                time.sleep(interval)


@app.command()
def resolve(
    task_id: str = typer.Argument(..., help="Blocked task ID to diagnose and re-queue."),
    auto_apply: bool = typer.Option(False, "--yes", "-y", help="Apply resolution without prompt."),
) -> None:
    """Send blocked task error summary + handover notes to Gemini and re-queue."""
    system_prompt = _load_orchestrator_prompt()
    with _gateway_client() as gw:
        res = gw.get(f"/tasks/{task_id}")
        if res.status_code == 404:
            console.print(f"[red]Task `{task_id}` not found.[/red]")
            raise typer.Exit(code=1)
        res.raise_for_status()
        data = res.json()

    task = data["task"]
    notes = data.get("related_handover_notes") or []

    user_prompt = (
        f"## Mode: Escalation Resolution\n"
        f"### Blocked Task\n{json.dumps(task, indent=2)}\n\n"
        f"### Relevant Handover Notes\n{json.dumps(notes, indent=2)}\n"
    )
    with console.status(f"[bold cyan]Diagnosing `{task_id}` with Gemini..."):
        raw = _call_gemini_text(system_prompt, user_prompt, json_mode=True)
    resolution = _parse_json_response(raw)

    console.print(
        Panel(
            f"[bold]Diagnosis:[/bold] {resolution.get('diagnosis')}\n\n"
            f"[bold]Updated Description:[/bold]\n{resolution.get('updated_description')}",
            title=f"Resolution Proposal for {task_id}",
            border_style="yellow",
        )
    )

    if not auto_apply and not typer.confirm("Re-queue task with this resolution?", default=True):
        console.print("[yellow]Aborted.[/yellow]")
        raise typer.Exit(code=0)

    with _gateway_client() as gw:
        apply_res = gw.post(
            f"/tasks/{task_id}/resolve",
            json={
                "updated_description": resolution["updated_description"],
                "updated_target_files": resolution.get("updated_target_files"),
                "reset_retry_count": bool(resolution.get("reset_retry_count", True)),
            },
        )
        apply_res.raise_for_status()

    console.print(f"[bold green]Task `{task_id}` resolved and pushed back to tasks:ready.[/bold green]")


@app.command()
def review(
    auto_merge: bool = typer.Option(False, "--merge", help="Skip merge confirmation prompt."),
) -> None:
    """Aggregate git diffs across completed branches, audit with Gemini, and merge to main."""
    system_prompt = _load_orchestrator_prompt()
    with _gateway_client() as gw:
        diffs_res = gw.get("/repo/diffs")
        diffs_res.raise_for_status()
        diff_data = diffs_res.json()

        notes_res = gw.get("/handover-notes", params={"limit": 30})
        notes_res.raise_for_status()
        notes = notes_res.json().get("handover_notes", [])

    branches = diff_data.get("branches") or []
    diffs = diff_data.get("diffs") or {}
    if not branches:
        console.print("[yellow]No completed `agent/*/*` branches found to review.[/yellow]")
        raise typer.Exit(code=0)

    aggregated_diff = "\n\n".join(
        f"=== Branch: {b} ===\n{diffs.get(b, '')}" for b in branches
    )
    user_prompt = (
        f"## Mode: Final Architectural Audit\n"
        f"Branches: {json.dumps(branches)}\n\n"
        f"### Sprint Handover Notes\n{json.dumps(notes, indent=2)}\n\n"
        f"### Aggregated Git Diff\n```diff\n{aggregated_diff[:60000]}\n```"
    )

    with console.status("[bold cyan]Running Gemini architectural diff audit..."):
        audit_md = _call_gemini_text(system_prompt, user_prompt, json_mode=False)

    console.print(Panel(audit_md, title="Gemini Architectural Audit", border_style="cyan"))

    should_merge = auto_merge or typer.confirm(
        f"Merge {len(branches)} branch(es) into `{diff_data.get('main_branch', 'main')}` and re-index Qdrant?",
        default=False,
    )
    if not should_merge:
        console.print("[yellow]Merge skipped; branches left intact.[/yellow]")
        raise typer.Exit(code=0)

    with _gateway_client() as gw:
        merge_res = gw.post("/repo/merge", json={"branches": branches})
        merge_res.raise_for_status()
        out = merge_res.json()

    console.print(
        f"[bold green]Merged branches into {diff_data.get('main_branch', 'main')}[/bold green] "
        f"(HEAD={out['merge']['head_sha'][:8]}). "
        f"Indexed {out['ingest']['indexed_files']} changed file(s) in Qdrant."
    )


if __name__ == "__main__":
    app()
