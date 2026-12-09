"""Isolated git worktrees: a specialist edits a private copy, never the live checkout.

A kept source patch stays in the session as a worktree path that is put on
``PYTHONPATH`` when the server starts. A reverted patch removes its worktree.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path
from typing import Any

_DIFF_HEADER = re.compile(r"^diff --git (?:(?:\"[^\"]*\")|(?:\S+)) (?:(?:\"[^\"]*\")|(?:\S+))$", re.M)
MODE_LINE = re.compile(r"^new mode (\d+)$", re.M)
_MAX_PATCH_BYTES = 2_000_000

# Harness-owned content lives in the worktree for the specialist to use, but it
# is not part of the source change being measured.
HARNESS_PATHS = (".agents", ".claude", ".dsh", "tuning_artifacts", "specialist_done.json", "AGENTS.md")


def _is_harness_path(path: str) -> bool:
    return any(path == item or path.startswith(item + "/") for item in HARNESS_PATHS)


class WorktreeError(Exception):
    """A git operation on the framework checkout failed."""


def _git(args: list[str], cwd: Path | str | None, timeout_s: float = 300.0) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
    )
    if completed.returncode != 0:
        raise WorktreeError(f"git {' '.join(args[:2])} failed: {(completed.stderr or completed.stdout).strip()[-1500:]}")
    return completed.stdout


def source_checkout_available(cfg: Any) -> bool:
    """Whether source work is possible locally or through a remote SSH checkout."""
    if cfg.get("executor.kind") == "ssh":
        return bool(cfg.get("framework.checkout"))
    return checkout_root(cfg) is not None


def checkout_root(cfg: Any) -> Path | None:
    """The vLLM-Ascend checkout a target file names, or ``None`` when source levers are unavailable."""
    value = cfg.get("framework.checkout")
    if not value:
        return None
    path = Path(str(value)).expanduser()
    try:
        path = path.resolve()
    except OSError:
        return None
    return path if (path / ".git").exists() else None


def create_worktree(cfg: Any, state: Any, *, attempt_id: str, work_dir: Path) -> Path:
    checkout = checkout_root(cfg)
    if checkout is None:
        raise WorktreeError("framework.checkout is not a git checkout; source patches are unavailable")
    path = work_dir / "worktrees" / attempt_id
    if path.exists():
        raise WorktreeError(f"worktree path already exists: {path}")
    branch = f"rsi/{state.session_id}/{attempt_id}"
    _git(["worktree", "add", "-b", branch, str(path), "HEAD"], cwd=checkout)
    return path


def patch_paths(diff: str) -> list[str]:
    """Files a unified git diff touches (the b/ side)."""
    paths: list[str] = []
    for match in _DIFF_HEADER.finditer(diff):
        line = match.group(0)[len("diff --git ") :]
        # Split on the boundary between the a-path and b-path: both share the same trailing text.
        middle = line.find(" b/")
        candidate = line[middle + 3 :] if middle >= 0 else line.split(" ")[-1]
        paths.append(candidate.strip().strip('"'))
    return paths


def patch_problems(diff: str, *, allowed_prefixes: list[str] | None = None) -> list[str]:
    """Safety checks on a specialist-produced diff; an empty list means it may be applied."""
    problems: list[str] = []
    if not diff.strip():
        problems.append("patch is empty")
        return problems
    if len(diff.encode("utf-8")) > _MAX_PATCH_BYTES:
        problems.append("patch is larger than 2 MB")
    if "GIT binary patch" in diff:
        problems.append("patch contains binary content")
    if ".." in diff.split("\n")[0] or any(part == ".." for path in patch_paths(diff) for part in path.split("/")):
        problems.append("patch contains a path that escapes the checkout (`..`)")
    for mode in MODE_LINE.findall(diff):
        if mode in ("120000", "160000"):
            problems.append(f"patch creates a symlink or submodule (mode {mode})")
    paths = patch_paths(diff)
    for path in paths:
        if path.startswith("/") or (len(path) > 1 and path[1] == ":"):
            problems.append(f"patch uses an absolute path: {path}")
        if path.startswith(".git/"):
            problems.append("patch touches repository metadata")
        if _is_harness_path(path):
            problems.append(f"patch touches harness-only path `{path}`")
        if allowed_prefixes is not None and not any(path.startswith(prefix) for prefix in allowed_prefixes):
            problems.append(f"patch touches `{path}`, outside the allowed paths {allowed_prefixes}")
    if not paths:
        problems.append("patch touches no file")
    return problems


def worktree_diff(worktree: Path) -> str:
    """Everything a specialist changed in ``worktree``, including new source files.

    Linked skills, agent instructions and operator-tuning artifacts are unstaged
    before producing the diff, so they can never become part of the candidate.
    """
    _git(["add", "-A", "--", "."], cwd=worktree)
    _git(["reset", "-q", "HEAD", "--", *HARNESS_PATHS], cwd=worktree)
    return _git(["diff", "--cached", "HEAD"], cwd=worktree)


def reset_worktree(worktree: Path) -> None:
    _git(["reset", "--hard", "HEAD"], cwd=worktree)
    _git(["clean", "-fdx", "--", "."], cwd=worktree)


def snapshot_source(worktree: Path, diff: str, destination: Path):
    from .util import write_text_atomic

    write_text_atomic(destination, diff)
    return {"base_commit": _git(["rev-parse", "HEAD"], worktree).strip(),
            "file": str(destination.resolve()), "sha256": hashlib.sha256(destination.read_bytes()).hexdigest()}


def verify_snapshot(worktree, snapshot):
    if _git(["rev-parse", "HEAD"], worktree).strip() != snapshot["base_commit"]:
        raise WorktreeError("decode source base commit changed")
    if hashlib.sha256(Path(snapshot["file"]).read_bytes()).hexdigest() != snapshot["sha256"]:
        raise WorktreeError("archived decode patch digest changed")
    if hashlib.sha256(worktree_diff(worktree).encode("utf-8")).hexdigest() != snapshot["sha256"]:
        raise WorktreeError("decode source worktree differs from the archived patch")


def restore_source(args):
    """Rebuild the retained source tree at its exact parent commit in a fresh directory."""
    patch = Path(args.patch).read_bytes()
    if hashlib.sha256(patch).hexdigest() != args.sha256 or not re.fullmatch("[0-9a-f]{40,64}", args.base_commit):
        raise SystemExit("invalid patch digest or base commit")
    dest = Path(args.out).resolve()
    if dest.exists():
        raise SystemExit("restore destination already exists")
    _git(["worktree", "add", "--detach", str(dest), args.base_commit], args.checkout)
    try:
        apply_patch(dest, patch.decode("utf-8"))
    except BaseException:
        _git(["worktree", "remove", "--force", str(dest)], args.checkout)
        raise
    print(f"Restored source worktree at {dest}")


def remove_worktree(cfg: Any, worktree: Path) -> None:
    checkout = checkout_root(cfg)
    if checkout is None:
        return
    try:
        _git(["worktree", "remove", "--force", str(worktree)], cwd=checkout)
    except WorktreeError:
        pass


def apply_patch(worktree: Path, diff: str) -> list[str]:
    """Apply a unified diff to ``worktree`` after a dry run; return the touched paths."""
    problems = patch_problems(diff)
    if problems:
        raise WorktreeError("patch rejected: " + "; ".join(problems))
    check = subprocess.run(
        ["git", "apply", "--check", "-"],
        cwd=str(worktree),
        input=diff,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    if check.returncode != 0:
        raise WorktreeError(f"patch does not apply cleanly: {check.stderr.strip()[-1500:]}")
    applied = subprocess.run(
        ["git", "apply", "-"],
        cwd=str(worktree),
        input=diff,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    if applied.returncode != 0:
        raise WorktreeError(f"patch failed to apply: {applied.stderr.strip()[-1500:]}")
    return patch_paths(diff)


def pythonpath_for(worktree: Path) -> str:
    """What to put on ``PYTHONPATH`` so that ``import vllm_ascend`` resolves to the patched copy."""
    return str(worktree)
