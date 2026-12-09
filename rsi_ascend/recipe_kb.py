"""Recipe knowledge base: per-workload memory across tuning sessions.

For every :class:`RecipeIdentity` the knowledge base stores what earlier
sessions proved: the best known configuration and metric, the lessons that
worked or failed, pitfalls, remaining gaps and a small provenance log.  A later
session starts from that state instead of from scratch, and a lookup that does
not match exactly falls back to the nearest recipe while reporting how much of
the identity had to be ignored to get there.

Storage is a single SQLite file.  Every mutating call runs its whole
read-modify-write cycle inside one ``BEGIN IMMEDIATE`` transaction, so
concurrent writers serialize and a crash cannot leave a half-written recipe.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import threading
import time
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

__all__ = [
    "IDENTITY_FIELDS",
    "KBHit",
    "LESSON_KINDS",
    "LOOKUP_TIERS",
    "Lesson",
    "Recipe",
    "RecipeIdentity",
    "RecipeKB",
]

IDENTITY_FIELDS: tuple[str, ...] = (
    "model",
    "hardware",
    "framework",
    "model_type",
    "architecture",
    "framework_version",
    "precision",
)

#: Valid ``Lesson.kind`` values.
LESSON_KINDS: tuple[str, ...] = ("worked", "failed", "pitfall", "gap")

# Recipe list that receives each lesson kind.
_LESSON_LIST: dict[str, str] = {
    "worked": "what_worked",
    "failed": "what_failed",
    "pitfall": "pitfalls",
    "gap": "remaining_gaps",
}

#: Lookup tiers tried in order, as ``(confidence, dropped_fields)``.
LOOKUP_TIERS: tuple[tuple[float, tuple[str, ...]], ...] = (
    (1.0, ()),
    (0.95, ("precision",)),
    (0.85, ("hardware",)),
    (0.72, ("framework_version",)),
    (0.6, ("hardware", "framework_version")),
)

_TABLE = "recipes"


@dataclass(frozen=True)
class RecipeIdentity:
    """The seven fields that identify a workload; every field must be a non-empty string."""

    model: str
    hardware: str
    framework: str
    model_type: str
    architecture: str
    framework_version: str
    precision: str

    def __post_init__(self) -> None:
        for name in IDENTITY_FIELDS:
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"identity field {name!r} must be a non-empty string, got {value!r}")

    def key(self) -> tuple[str, ...]:
        """Return the field values in ``IDENTITY_FIELDS`` order."""
        return tuple(getattr(self, name) for name in IDENTITY_FIELDS)

    def canonical_id(self) -> str:
        """Return ``model=<v>;hardware=<v>;...`` in field order, each value percent-encoded."""
        return ";".join(
            f"{name}={urllib.parse.quote(getattr(self, name), safe='')}" for name in IDENTITY_FIELDS
        )


@dataclass
class Lesson:
    """One thing a session learned; ``created_unix`` defaults to now."""

    text: str
    kind: str  # one of LESSON_KINDS; enforced by RecipeKB, not at construction
    gain_pct: float | None = None
    step: str | None = None
    created_unix: float | None = None

    def __post_init__(self) -> None:
        if self.created_unix is None:
            self.created_unix = time.time()


@dataclass
class Recipe:
    """Everything the knowledge base remembers about one identity."""

    identity: RecipeIdentity
    best_config: dict[str, Any]
    best_metric: float | None
    metric_name: str | None
    what_worked: list[Lesson]
    what_failed: list[Lesson]
    pitfalls: list[Lesson]
    remaining_gaps: list[Lesson]
    sessions: int
    stack_fingerprint: str | None
    provenance: list[dict[str, Any]]
    updated_unix: float


@dataclass
class KBHit:
    """A lookup result: the recipe plus how well its identity matched the request."""

    confidence: float
    dropped_fields: tuple[str, ...]  # identity fields that had to be ignored to match
    recipe: Recipe


def _schema(table: str) -> list[str]:
    """Return the DDL: one table, plus one index per lookup tier the existing keys cannot serve.

    Rows live in a single table with a JSON column holding the whole recipe and
    indexed NOT NULL columns for the seven identity fields, so every tier is a
    plain ``WHERE field = ? AND ...`` over the fields it keeps.
    """
    columns = ", ".join(f"{name} TEXT NOT NULL" for name in IDENTITY_FIELDS)
    statements = [
        f"CREATE TABLE IF NOT EXISTS {table} ("
        f"{columns},"
        " best_metric REAL,"
        " updated_unix REAL NOT NULL,"
        " recipe TEXT NOT NULL,"
        f" PRIMARY KEY ({', '.join(IDENTITY_FIELDS)}))"
    ]
    # A tier is served by any index whose key starts with the tier's kept fields.
    keys: list[tuple[str, ...]] = [IDENTITY_FIELDS]  # the primary key
    for number, (_, dropped) in enumerate(LOOKUP_TIERS, start=1):
        kept = tuple(name for name in IDENTITY_FIELDS if name not in dropped)
        if any(key[: len(kept)] == kept for key in keys):
            continue
        statements.append(
            f"CREATE INDEX IF NOT EXISTS {table}_tier{number} ON {table} ({', '.join(kept)})"
        )
        keys.append(kept)
    return statements


def _check_kind(lesson: Lesson) -> None:
    """Raise ``ValueError`` unless ``lesson.kind`` is a known kind."""
    if lesson.kind not in _LESSON_LIST:
        raise ValueError(f"unknown lesson kind {lesson.kind!r}; expected one of {LESSON_KINDS}")


def _append_lesson(recipe: Recipe, lesson: Lesson) -> None:
    """Append an already validated ``lesson`` to the list its kind belongs to."""
    getattr(recipe, _LESSON_LIST[lesson.kind]).append(lesson)


def _event(session_id: str, name: str) -> dict[str, Any]:
    """Return one provenance record."""
    return {"session_id": session_id, "unix": time.time(), "event": name}


def _apply_best(
    recipe: Recipe,
    best_config: dict[str, Any] | None,
    best_metric: float | None,
    metric_name: str | None,
    stack_fingerprint: str | None,
) -> None:
    """Overwrite the best-known stack, only when a new one is given that is at least as good."""
    if best_config is None or best_metric is None:
        return
    if recipe.best_metric is not None:
        worse = best_metric > recipe.best_metric if metric_name == "tpot_avg_ms" else best_metric < recipe.best_metric
        if worse:
            return
    recipe.best_config = best_config
    recipe.best_metric = best_metric
    recipe.metric_name = metric_name
    recipe.stack_fingerprint = stack_fingerprint


def _encode_lesson(lesson: Lesson) -> dict[str, Any]:
    return {
        "text": lesson.text,
        "kind": lesson.kind,
        "gain_pct": lesson.gain_pct,
        "step": lesson.step,
        "created_unix": lesson.created_unix,
    }


def _decode_lesson(data: dict[str, Any]) -> Lesson:
    return Lesson(
        text=data["text"],
        kind=data["kind"],
        gain_pct=data.get("gain_pct"),
        step=data.get("step"),
        created_unix=data.get("created_unix"),
    )


def _encode(recipe: Recipe) -> str:
    """Serialize a whole recipe to one JSON document."""
    return json.dumps(
        {
            "identity": dict(zip(IDENTITY_FIELDS, recipe.identity.key())),
            "best_config": recipe.best_config,
            "best_metric": recipe.best_metric,
            "metric_name": recipe.metric_name,
            "what_worked": [_encode_lesson(item) for item in recipe.what_worked],
            "what_failed": [_encode_lesson(item) for item in recipe.what_failed],
            "pitfalls": [_encode_lesson(item) for item in recipe.pitfalls],
            "remaining_gaps": [_encode_lesson(item) for item in recipe.remaining_gaps],
            "sessions": recipe.sessions,
            "stack_fingerprint": recipe.stack_fingerprint,
            "provenance": recipe.provenance,
            "updated_unix": recipe.updated_unix,
        },
        ensure_ascii=False,
    )


def _decode(text: str) -> Recipe:
    """Rebuild the recipe exactly as it was written."""
    data = json.loads(text)
    return Recipe(
        identity=RecipeIdentity(**data["identity"]),
        best_config=data["best_config"],
        best_metric=data["best_metric"],
        metric_name=data["metric_name"],
        what_worked=[_decode_lesson(item) for item in data["what_worked"]],
        what_failed=[_decode_lesson(item) for item in data["what_failed"]],
        pitfalls=[_decode_lesson(item) for item in data["pitfalls"]],
        remaining_gaps=[_decode_lesson(item) for item in data["remaining_gaps"]],
        sessions=data["sessions"],
        stack_fingerprint=data["stack_fingerprint"],
        provenance=data["provenance"],
        updated_unix=data["updated_unix"],
    )


class RecipeKB:
    """SQLite-backed recipe memory keyed by :class:`RecipeIdentity`.

    Reads are plain selects.  Each public mutator performs its read-modify-write
    cycle inside one ``BEGIN IMMEDIATE`` transaction, which takes the database
    write lock up front: concurrent writers (threads or processes) serialize,
    and an interrupted or failing call leaves the previous recipe intact.
    """

    def __init__(self, path: str | Path, *, metric: str | None = None) -> None:
        self._table = "recipes_tpot" if metric == "tpot_avg_ms" else _TABLE
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.path), timeout=30.0, isolation_level=None, check_same_thread=False
        )
        with self._lock, self._transaction():
            for statement in _schema(self._table):
                self._conn.execute(statement)

    @contextlib.contextmanager
    def _transaction(self) -> Iterator[None]:
        """Run the block as one ``BEGIN IMMEDIATE`` transaction; roll back on any error."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise

    @staticmethod
    def _where(fields: Sequence[str]) -> str:
        """Return the equality predicate over ``fields`` (trusted column names)."""
        return " AND ".join(f"{name} = ?" for name in fields)

    def _select(self, sql: str, params: Sequence[str | float | None]) -> str | None:
        """Run a single-column select under the lock; return the first value or ``None``."""
        with self._lock:
            cursor = self._conn.execute(sql, params)
            rows = cursor.fetchall()
            cursor.close()
        return None if not rows else str(rows[0][0])

    def _load_or_new(self, identity: RecipeIdentity) -> Recipe:
        """Return the stored recipe, or a fresh empty one.  Only valid inside a transaction."""
        text = self._select(
            f"SELECT recipe FROM {self._table} WHERE {self._where(IDENTITY_FIELDS)}", identity.key()
        )
        if text is not None:
            return _decode(text)
        return Recipe(
            identity=identity,
            best_config={},
            best_metric=None,
            metric_name=None,
            what_worked=[],
            what_failed=[],
            pitfalls=[],
            remaining_gaps=[],
            sessions=0,
            stack_fingerprint=None,
            provenance=[],
            updated_unix=time.time(),
        )

    def _store(self, recipe: Recipe) -> None:
        """Write ``recipe`` to its row.  Only valid inside a transaction."""
        placeholders = ", ".join("?" * (len(IDENTITY_FIELDS) + 3))
        self._conn.execute(
            f"INSERT OR REPLACE INTO {self._table}"
            f" ({', '.join(IDENTITY_FIELDS)}, best_metric, updated_unix, recipe)"
            f" VALUES ({placeholders})",
            (*recipe.identity.key(), recipe.best_metric, recipe.updated_unix, _encode(recipe)),
        )

    def lookup(self, identity: RecipeIdentity, *, min_confidence: float = 0.7) -> KBHit | None:
        """Return the best recipe from the first tier that has a row and clears ``min_confidence``.

        Within a tier the row with the highest ``best_metric`` wins and rows
        without a metric lose.  ``None`` is returned when no tier qualifies.
        """
        for confidence, dropped in LOOKUP_TIERS:
            if confidence < min_confidence:
                continue
            kept = [name for name in IDENTITY_FIELDS if name not in dropped]
            order = "ASC" if self._table == "recipes_tpot" else "DESC"
            sql = (
                f"SELECT recipe FROM {self._table} WHERE {self._where(kept)}"
                f" ORDER BY best_metric IS NULL, best_metric {order}, updated_unix DESC LIMIT 1"
            )
            text = self._select(sql, [getattr(identity, name) for name in kept])
            if text is not None:
                return KBHit(confidence=confidence, dropped_fields=dropped, recipe=_decode(text))
        return None

    def get(self, identity: RecipeIdentity) -> Recipe | None:
        """Return the recipe stored under exactly ``identity``, or ``None``."""
        text = self._select(
            f"SELECT recipe FROM {self._table} WHERE {self._where(IDENTITY_FIELDS)}", identity.key()
        )
        return None if text is None else _decode(text)

    def all(self) -> list[Recipe]:
        """Return every stored recipe, ordered by identity fields."""
        with self._lock:
            cursor = self._conn.execute(
                f"SELECT recipe FROM {self._table} ORDER BY {', '.join(IDENTITY_FIELDS)}"
            )
            rows = cursor.fetchall()
            cursor.close()
        return [_decode(str(row[0])) for row in rows]

    def register_session(self, identity: RecipeIdentity, *, session_id: str) -> None:
        """Create the recipe if absent, count one more session and log the event."""
        with self._lock, self._transaction():
            recipe = self._load_or_new(identity)
            recipe.sessions += 1
            recipe.provenance.append(_event(session_id, "session_registered"))
            recipe.updated_unix = time.time()
            self._store(recipe)

    def add_lesson(
        self,
        identity: RecipeIdentity,
        lesson: Lesson,
        *,
        session_id: str,
        best_config: dict[str, Any] | None = None,
        best_metric: float | None = None,
        metric_name: str | None = None,
        stack_fingerprint: str | None = None,
    ) -> None:
        """Append one lesson (creating the recipe if absent) and apply the "only if best" rule."""
        _check_kind(lesson)
        with self._lock, self._transaction():
            recipe = self._load_or_new(identity)
            _append_lesson(recipe, lesson)
            recipe.provenance.append(_event(session_id, "lesson"))
            _apply_best(recipe, best_config, best_metric, metric_name, stack_fingerprint)
            recipe.updated_unix = time.time()
            self._store(recipe)

    def close_session(
        self,
        identity: RecipeIdentity,
        *,
        session_id: str,
        lessons: list[Lesson],
        best_config: dict[str, Any] | None = None,
        best_metric: float | None = None,
        metric_name: str | None = None,
        stack_fingerprint: str | None = None,
    ) -> None:
        """Record a finished session atomically: its lessons, its best result and the closing event.

        Every lesson is appended exactly as :meth:`add_lesson` would, then the
        "only if best" rule is applied once.  The session counter is not touched;
        :meth:`register_session` owns it.
        """
        for lesson in lessons:
            _check_kind(lesson)
        with self._lock, self._transaction():
            recipe = self._load_or_new(identity)
            for lesson in lessons:
                _append_lesson(recipe, lesson)
                recipe.provenance.append(_event(session_id, "lesson"))
            _apply_best(recipe, best_config, best_metric, metric_name, stack_fingerprint)
            recipe.provenance.append(_event(session_id, "session_closed"))
            recipe.updated_unix = time.time()
            self._store(recipe)

    def close(self) -> None:
        """Close the connection; committed recipes are already durable on disk."""
        with self._lock:
            self._conn.close()

    def __enter__(self) -> RecipeKB:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
