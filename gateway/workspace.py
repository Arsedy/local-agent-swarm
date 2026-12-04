"""Workspace, git worktree, diff aggregation, and verification helpers."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

IGNORED_DIRS = {
    ".git",
    ".worktrees",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".venv",
    "venv",
    "node_modules",
    "dist",
    "build",
}


def resolve_safe_path(root: Path, rel_path: str) -> Path:
    """Resolve rel_path strictly inside root, blocking path traversal."""
    cleaned = rel_path.strip().lstrip("/")
    if not cleaned:
        raise ValueError("Relative path cannot be empty.")
    root_resolved = root.resolve()
    target = (root_resolved / cleaned).resolve()
    if target != root_resolved and root_resolved not in target.parents:
        raise ValueError(f"Path traversal blocked: {rel_path}")
    return target


def resolve_workspace_root(
    repo_path: Path,
    worktrees_dir: Path,
    worktree_name: str | None = None,
) -> Path:
    """Return either the main repo path or an isolated worktree directory."""
    if not worktree_name:
        return repo_path.resolve()
    safe_name = os.path.basename(worktree_name.strip())
    if not safe_name or safe_name in {".", ".."}:
        raise ValueError(f"Invalid worktree name: {worktree_name}")
    wt_path = (worktrees_dir.resolve() / safe_name).resolve()
    if not wt_path.exists():
        raise FileNotFoundError(f"Worktree does not exist: {wt_path}")
    return wt_path


def list_repo_files(repo_path: Path) -> list[str]:
    """List relative file paths in the target repository."""
    root = repo_path.resolve()
    files: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
        for filename in sorted(filenames):
            full = Path(dirpath) / filename
            rel = full.relative_to(root).as_posix()
            files.append(rel)
    return files


async def _run_cmd(cmd: list[str], cwd: Path, timeout: int = 120) -> tuple[int, str]:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(cwd),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        stdout_bytes, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.communicate()
        return 124, f"Command timed out after {timeout}s: {' '.join(cmd)}"
    output = stdout_bytes.decode("utf-8", errors="replace")
    return int(proc.returncode or 0), output


async def run_verification(workspace_root: Path) -> dict[str, Any]:
    """Run ruff check and pytest inside workspace_root; return compact last-50-line output."""
    ruff_code, ruff_out = await _run_cmd(["ruff", "check", "."], cwd=workspace_root)
    pytest_code, pytest_out = await _run_cmd(["pytest", "-q"], cwd=workspace_root)

    # Pytest exit code 5 means no tests collected; treat missing test suite cleanly if ruff passes.
    tests_ok = pytest_code in {0, 5}
    passed = (ruff_code == 0) and tests_ok

    combined = (
        f"$ ruff check . (exit={ruff_code})\n{ruff_out.strip()}\n\n"
        f"$ pytest -q (exit={pytest_code})\n{pytest_out.strip()}"
    ).strip()
    tail_lines = combined.splitlines()[-50:]
    return {
        "passed": passed,
        "ruff_exit_code": ruff_code,
        "pytest_exit_code": pytest_code,
        "tail_output": "\n".join(tail_lines),
    }


async def collect_branch_diffs(
    repo_path: Path,
    main_branch: str,
    branches: list[str] | None = None,
) -> dict[str, Any]:
    """Collect git diffs across completed agent branches against main_branch."""
    root = repo_path.resolve()
    if branches is None:
        code, out = await _run_cmd(
            ["git", "for-each-ref", "--format=%(refname:short)", "refs/heads/agent/"],
            cwd=root,
        )
        if code != 0:
            return {"main_branch": main_branch, "branches": [], "diffs": {}, "error": out}
        branches = [line.strip() for line in out.splitlines() if line.strip()]

    diffs: dict[str, str] = {}
    for branch in branches:
        code, diff_out = await _run_cmd(
            ["git", "diff", f"{main_branch}...{branch}"],
            cwd=root,
        )
        diffs[branch] = diff_out if code == 0 else f"Error computing diff: {diff_out}"

    return {
        "main_branch": main_branch,
        "branches": branches,
        "diffs": diffs,
    }


async def merge_branches_to_main(
    repo_path: Path,
    main_branch: str,
    branches: list[str],
) -> dict[str, Any]:
    """Merge approved agent branches into main_branch sequentially."""
    root = repo_path.resolve()
    code, checkout_out = await _run_cmd(["git", "checkout", main_branch], cwd=root)
    if code != 0:
        raise RuntimeError(f"Failed to checkout {main_branch}: {checkout_out}")

    merged: list[str] = []
    for branch in branches:
        merge_code, merge_out = await _run_cmd(
            ["git", "merge", "--no-ff", branch, "-m", f"swarm: merge {branch}"],
            cwd=root,
        )
        if merge_code != 0:
            await _run_cmd(["git", "merge", "--abort"], cwd=root)
            raise RuntimeError(f"Merge conflict on {branch}: {merge_out}")
        merged.append(branch)

    _, head_sha = await _run_cmd(["git", "rev-parse", "HEAD"], cwd=root)
    return {"merged_branches": merged, "head_sha": head_sha.strip()}
