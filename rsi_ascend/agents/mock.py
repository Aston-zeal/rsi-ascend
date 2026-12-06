"""A scripted backend for offline runs and tests.

The script is a JSONL file (or a list of items). Each item is consumed in
order by the call it is written for:

* ``{"turn": "<reply text>"}`` or a bare string: the next planner reply;
* ``{"task": {"text": "...", "files": {"relative/path": "content"}, "done": {...}}}``:
  the next specialist task result.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .base import AgentBackend, AgentReply, TaskResult


def load_script(source: Any) -> list[Any]:
    """Load script items.

    Each non-blank, non-comment line of a script file is one item: a JSON object
    such as ``{"turn": ...}`` or ``{"task": ...}``, a bare intent envelope (used
    as a planner reply), or any other text (also used as a planner reply, as
    written, which is how prose-wrapped replies are simulated).
    """
    if source is None:
        packaged = Path(__file__).resolve().parent.parent / "examples" / "mock_agent.jsonl"
        if not packaged.is_file():
            return []
        source = packaged
    if isinstance(source, (list, tuple)):
        return list(source)
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"mock agent script not found: {path}")
    items: list[Any] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            item: Any = json.loads(raw)
        except ValueError:
            item = {"turn": raw}
        if isinstance(item, dict) and "intents" in item:
            item = {"turn": json.dumps(item)}
        items.append(item)
    return items


class MockBackend(AgentBackend):
    name = "mock"

    def __init__(self, script: Any = None) -> None:
        self._items = load_script(script)
        self.turns_served = 0
        self.tasks_served = 0

    def _next(self, key: str) -> Any:
        for index, item in enumerate(self._items):
            if isinstance(item, str):
                if key == "turn":
                    del self._items[index]
                    return item
                continue
            if isinstance(item, dict) and key in item:
                del self._items[index]
                return item[key]
        return None

    def run_turn(self, system_prompt: str, user_prompt: str) -> AgentReply:
        reply = self._next("turn")
        self.turns_served += 1
        return AgentReply(text="" if reply is None else str(reply), ok=True)

    def run_task(self, *, workspace: str, instructions: str, task_prompt: str, timeout_s: float) -> TaskResult:
        task = self._next("task")
        self.tasks_served += 1
        if not isinstance(task, dict):
            return TaskResult(ok=False, error="mock backend has no scripted task left")
        root = Path(workspace)
        files: list[str] = []
        for relative, content in (task.get("files") or {}).items():
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(str(content), encoding="utf-8")
            files.append(relative)
        ok = bool(task.get("ok", True))
        done = task.get("done")
        if isinstance(done, dict):
            (root / "specialist_done.json").write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
        return TaskResult(
            ok=ok,
            text=str(task.get("text", "mock specialist finished")),
            error=None if ok else str(task.get("error", "mock specialist failed")),
            files=files,
            done=done,
        )
