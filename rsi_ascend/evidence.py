"""Best-effort collection of deployment logs into local evidence artifacts."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .config import Config
from .executor import Executor


def _safe_stem(source: str) -> str:
    """Derive a traversal-safe, readable file stem from a local or remote path."""
    trimmed = source.rstrip("/\\")
    basename = re.split(r"[/\\]", trimmed)[-1] if trimmed else "component"
    if basename.lower().endswith(".log"):
        basename = basename[:-4]
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", basename).strip("._-")
    return (stem or "component")[:80]


def _tail_bytes(text: str, max_bytes: int) -> bytes:
    """Keep at most the last ``max_bytes`` UTF-8 bytes without splitting a character."""
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return encoded
    if max_bytes == 0:
        return b""
    return encoded[-max_bytes:].decode("utf-8", errors="ignore").encode("utf-8")


class LogCollector:
    """Copy bounded component log tails locally and always record an index."""

    def __init__(self, cfg: Config, executor: Executor) -> None:
        self.cfg = cfg
        self.executor = executor

    def collect(self, *, local_dir: Path, primary_log: str | None) -> dict[str, Any]:
        """Collect the primary and configured logs, raising only when required.

        Every attempted source receives an index entry. Failed reads do not stop
        later logs from being collected; ``evidence.required`` is enforced only
        after the index has been written.
        """
        logs_dir = Path(local_dir) / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        max_bytes = int(self.cfg.get("evidence.max_bytes_per_log", 1048576))
        if max_bytes < 0:
            raise ValueError("evidence.max_bytes_per_log must be non-negative")

        sources: list[str] = []
        if primary_log:
            sources.append(str(primary_log))
        sources.extend(str(path) for path in (self.cfg.get("evidence.log_paths", []) or []))

        entries: list[dict[str, Any]] = []
        used_names: set[str] = set()
        for source in sources:
            destination = self._destination(logs_dir, source, used_names)
            try:
                text = self.executor.read_text(source)
                content = _tail_bytes(text, max_bytes)
                destination.write_bytes(content)
            except Exception as exc:
                # Collection is best-effort unless the required gate is checked below.
                entries.append(
                    {
                        "source": source,
                        "local_path": None,
                        "bytes": 0,
                        "error": str(exc) or type(exc).__name__,
                    }
                )
            else:
                entries.append(
                    {
                        "source": source,
                        "local_path": str(destination),
                        "bytes": len(content),
                        "error": None,
                    }
                )

        summary: dict[str, Any] = {
            "collected": sum(1 for entry in entries if entry["error"] is None),
            "failed": sum(1 for entry in entries if entry["error"] is not None),
            "entries": entries,
        }
        index_path = logs_dir / "index.json"
        index_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        if summary["failed"] and bool(self.cfg.get("evidence.required", False)):
            failed_sources = ", ".join(
                entry["source"] for entry in entries if entry["error"] is not None
            )
            raise RuntimeError(
                f"required log evidence could not be collected: {failed_sources}; "
                f"index written to {index_path}"
            )
        return summary

    @staticmethod
    def _destination(logs_dir: Path, source: str, used_names: set[str]) -> Path:
        """Choose a unique local name, including when sources share a basename."""
        stem = _safe_stem(source)
        candidate = f"{stem}.log"
        sequence = 2
        while candidate.casefold() in used_names:
            candidate = f"{stem}-{sequence}.log"
            sequence += 1
        used_names.add(candidate.casefold())
        return logs_dir / candidate
