"""Small helpers shared by the harness: canonical JSON, fingerprints, atomic files."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

_JSONTypeError = TypeError


def utcnow() -> float:
    """Wall-clock seconds since the epoch (UTC)."""
    return time.time()


def canonical_json(obj: Any) -> str:
    """JSON with sorted keys and no insignificant whitespace; the basis of every fingerprint."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256_hex(obj: Any) -> str:
    """SHA-256 of the canonical JSON form of ``obj``."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def fingerprint(obj: Any) -> str:
    """A short, stable identifier for a JSON-serializable object (first 16 hex digits)."""
    return sha256_hex(obj)[:16]


def _atomic_write(path: Path, data: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def write_json_atomic(path: Path | str, obj: Any) -> None:
    """Write ``obj`` as JSON so that a crash leaves either the old file or the new one."""
    _atomic_write(Path(path), json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n")


def write_text_atomic(path: Path | str, text: str) -> None:
    _atomic_write(Path(path), text)


def read_json(path: Path | str) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_structured(path: Path | str) -> dict:
    """Load a JSON or YAML mapping.

    YAML needs PyYAML (``pip install rsi-ascend[yaml]``). When it is missing the
    loader says so instead of silently mis-parsing the file.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise RuntimeError(
                f"{path.name} is YAML but PyYAML is not installed; "
                "install it with `pip install PyYAML` or use a .json target file"
            ) from exc
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping at the top level")
    return data


def deep_merge(base: dict, override: dict | None) -> dict:
    """Return a new dict: ``override`` wins over ``base``; nested mappings merge recursively."""
    result: dict = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def env_value(value: Any) -> str:
    """Render a config value the way an environment variable needs it."""
    if isinstance(value, bool):
        return "1" if value else "0"
    return str(value)


def short(text: Any, limit: int = 160) -> str:
    """One-line, length-limited rendering for logs and prompts."""
    rendered = " ".join(str(text).split())
    return rendered if len(rendered) <= limit else rendered[: limit - 1] + "…"


def fmt_duration(seconds: float) -> str:
    """Human-readable duration such as ``2h 05m`` or ``4m 12s``."""
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"
