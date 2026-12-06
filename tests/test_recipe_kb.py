"""Tests for ``rsi_ascend.recipe_kb``: pytest and the standard library only."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import urllib.parse
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from rsi_ascend.recipe_kb import (
    IDENTITY_FIELDS,
    KBHit,
    LESSON_KINDS,
    LOOKUP_TIERS,
    Lesson,
    RecipeIdentity,
    RecipeKB,
)

BASE: dict[str, str] = {
    "model": "Qwen2.5-7B-Instruct",
    "hardware": "Ascend910B4",
    "framework": "vllm-ascend",
    "model_type": "llm",
    "architecture": "Qwen2ForCausalLM",
    "framework_version": "0.9.2",
    "precision": "bfloat16",
}

# (how the stored row differs from the queried identity, confidence, dropped fields)
TIERS = [
    ({}, 1.0, ()),
    ({"precision": "float16"}, 0.95, ("precision",)),
    ({"hardware": "Ascend910B3"}, 0.85, ("hardware",)),
    ({"framework_version": "0.9.1"}, 0.72, ("framework_version",)),
    ({"hardware": "Ascend910B3", "framework_version": "0.9.1"}, 0.6, ("hardware", "framework_version")),
]


def ident(**overrides: str) -> RecipeIdentity:
    """Return a valid identity with the given fields overridden."""
    return RecipeIdentity(**{**BASE, **overrides})


def open_kb(tmp_path: Path) -> RecipeKB:
    return RecipeKB(tmp_path / "kb.sqlite")


def record(kb: RecipeKB, identity: RecipeIdentity, metric: float | None, config: dict | None = None) -> None:
    """Store a best result (``config`` is only meaningful together with ``metric``)."""
    kb.add_lesson(
        identity,
        Lesson("tuned", "worked"),
        session_id="s",
        best_config=config if metric is not None else None,
        best_metric=metric,
    )


# --- identity ---------------------------------------------------------------------


def test_identity_fields_order() -> None:
    assert IDENTITY_FIELDS == (
        "model", "hardware", "framework", "model_type", "architecture", "framework_version", "precision",
    )


def test_canonical_id_format() -> None:
    identity = ident(model="Qwen/Qwen2.5 7B")
    # key(): values in IDENTITY_FIELDS order
    assert identity.key() == tuple(getattr(identity, name) for name in IDENTITY_FIELDS)
    assert identity.key()[:2] == ("Qwen/Qwen2.5 7B", BASE["hardware"])
    # canonical_id(): "<field>=<value>" joined by ";" in field order, values percent-encoded with safe=""
    expected = ";".join(
        f"{name}={urllib.parse.quote(getattr(identity, name), safe='')}" for name in IDENTITY_FIELDS
    )
    assert identity.canonical_id() == expected
    assert identity.canonical_id().startswith(
        "model=Qwen%2FQwen2.5%207B;hardware=Ascend910B4;framework=vllm-ascend;model_type=llm;"
    )
    assert " " not in identity.canonical_id() and "/" not in identity.canonical_id()
    # stable across equal identities and reversible field by field
    assert identity.canonical_id() == ident(model="Qwen/Qwen2.5 7B").canonical_id()
    pairs = [part.split("=", 1) for part in identity.canonical_id().split(";")]
    assert [name for name, _ in pairs] == list(IDENTITY_FIELDS)
    assert [urllib.parse.unquote(value) for _, value in pairs] == list(identity.key())


def test_identity_is_frozen_and_hashable() -> None:
    assert hash(ident()) == hash(ident())
    with pytest.raises(FrozenInstanceError):
        ident().model = "other"  # type: ignore[misc]


@pytest.mark.parametrize("field", IDENTITY_FIELDS)
@pytest.mark.parametrize("blank", ["", "   ", "\t\n"])
def test_identity_rejects_blank_fields(field: str, blank: str) -> None:
    with pytest.raises(ValueError):
        ident(**{field: blank})


def test_identity_rejects_non_string_field() -> None:
    with pytest.raises(ValueError):
        RecipeIdentity(**{**BASE, "model": 7})


# --- lookup -----------------------------------------------------------------------


def test_lookup_tiers_match_spec() -> None:
    assert LOOKUP_TIERS == tuple((confidence, dropped) for _, confidence, dropped in TIERS)


@pytest.mark.parametrize(("stored", "confidence", "dropped"), TIERS)
def test_lookup_tiers(tmp_path: Path, stored: dict, confidence: float, dropped: tuple) -> None:
    kb = open_kb(tmp_path)
    kb.register_session(ident(**stored), session_id="s1")
    hit = kb.lookup(ident(), min_confidence=0.5)
    assert isinstance(hit, KBHit)
    assert hit.confidence == confidence
    assert hit.dropped_fields == dropped
    assert hit.recipe.identity == ident(**stored)
    if confidence < 1.0:  # no higher tier had a row
        assert kb.lookup(ident(), min_confidence=confidence + 0.01) is None


def test_lookup_returns_none_below_min_confidence(tmp_path: Path) -> None:
    kb = open_kb(tmp_path)
    kb.register_session(ident(hardware="Ascend910B3", framework_version="0.9.1"), session_id="s1")
    assert kb.lookup(ident()) is None  # the default 0.7 rejects tier 5
    assert kb.lookup(ident(), min_confidence=0.61) is None
    hit = kb.lookup(ident(), min_confidence=0.6)  # "at least" is inclusive
    assert hit is not None and hit.confidence == 0.6
    kb.register_session(ident(), session_id="s2")  # an exact row now exists
    hit = kb.lookup(ident(), min_confidence=1.0)
    assert hit is not None and hit.confidence == 1.0
    assert kb.lookup(ident(), min_confidence=1.01) is None


def test_lookup_on_empty_kb_returns_none(tmp_path: Path) -> None:
    kb = open_kb(tmp_path)
    assert kb.lookup(ident()) is None
    assert kb.get(ident()) is None
    assert kb.all() == []


def test_lookup_prefers_highest_best_metric_within_tier(tmp_path: Path) -> None:
    kb = open_kb(tmp_path)
    for hardware, metric in (("H-low", 10.0), ("H-high", 25.0), ("H-none", None)):
        record(kb, ident(hardware=hardware), metric, {"hw": hardware})
    hit = kb.lookup(ident(hardware="H-other"), min_confidence=0.8)
    assert hit is not None
    assert (hit.confidence, hit.dropped_fields) == (0.85, ("hardware",))
    assert hit.recipe.identity == ident(hardware="H-high")
    assert hit.recipe.best_metric == 25.0


def test_lookup_row_without_metric_loses_but_still_matches(tmp_path: Path) -> None:
    kb = open_kb(tmp_path)
    kb.register_session(ident(model="M2", hardware="H-none"), session_id="s")
    record(kb, ident(model="M2", hardware="H-low"), 0.5)
    hit = kb.lookup(ident(model="M2", hardware="H-other"))
    assert hit is not None and hit.recipe.identity == ident(model="M2", hardware="H-low")
    kb.register_session(ident(model="M3", hardware="H-none"), session_id="s")
    hit = kb.lookup(ident(model="M3", hardware="H-other"))
    assert hit is not None
    assert hit.recipe.identity == ident(model="M3", hardware="H-none")
    assert hit.recipe.best_metric is None


def test_lookup_prefers_higher_tier_over_higher_metric(tmp_path: Path) -> None:
    kb = open_kb(tmp_path)
    kb.register_session(ident(), session_id="s")  # exact match, no metric
    record(kb, ident(precision="float16"), 99.0)
    hit = kb.lookup(ident())
    assert hit is not None
    assert (hit.confidence, hit.dropped_fields) == (1.0, ())
    assert hit.recipe.identity == ident() and hit.recipe.best_metric is None


# --- register_session / add_lesson ------------------------------------------------


def test_register_session_increments_sessions(tmp_path: Path) -> None:
    kb = open_kb(tmp_path)
    assert kb.get(ident()) is None
    kb.register_session(ident(), session_id="s1")
    recipe = kb.get(ident())
    assert recipe is not None
    assert recipe.identity == ident()
    assert recipe.sessions == 1
    assert recipe.best_metric is None and recipe.best_config == {}
    assert recipe.what_worked == recipe.what_failed == recipe.pitfalls == recipe.remaining_gaps == []
    kb.register_session(ident(), session_id="s2")
    recipe = kb.get(ident())
    assert recipe is not None and recipe.sessions == 2
    assert [(p["event"], p["session_id"]) for p in recipe.provenance] == [
        ("session_registered", "s1"),
        ("session_registered", "s2"),
    ]
    assert all(set(p) == {"session_id", "unix", "event"} and isinstance(p["unix"], float) for p in recipe.provenance)


def test_add_lesson_routes_kinds_to_lists(tmp_path: Path) -> None:
    kb = open_kb(tmp_path)
    assert LESSON_KINDS == ("worked", "failed", "pitfall", "gap")
    before = time.time()
    for kind in LESSON_KINDS:
        kb.add_lesson(ident(), Lesson(f"lesson {kind}", kind, gain_pct=1.5, step="quant"), session_id="s1")
    recipe = kb.get(ident())
    assert recipe is not None
    lists = {
        "worked": recipe.what_worked,
        "failed": recipe.what_failed,
        "pitfall": recipe.pitfalls,
        "gap": recipe.remaining_gaps,
    }
    for kind, lessons in lists.items():
        assert len(lessons) == 1
        assert (lessons[0].kind, lessons[0].text) == (kind, f"lesson {kind}")
        assert (lessons[0].gain_pct, lessons[0].step) == (1.5, "quant")
        assert before <= lessons[0].created_unix <= time.time()  # defaults to now
    assert recipe.sessions == 0  # add_lesson never touches the session counter
    assert [p["event"] for p in recipe.provenance] == ["lesson"] * 4
    assert recipe.updated_unix >= before
    # an explicit created_unix is kept
    kb.add_lesson(ident(), Lesson("old", "gap", created_unix=123.0), session_id="s1")
    recipe = kb.get(ident())
    assert recipe is not None and recipe.remaining_gaps[-1].created_unix == 123.0


def test_add_lesson_rejects_unknown_kind(tmp_path: Path) -> None:
    kb = open_kb(tmp_path)
    bad = Lesson("mystery", "rumour")  # constructing it is fine; storing it is not
    with pytest.raises(ValueError):
        kb.add_lesson(ident(), bad, session_id="s1")
    assert kb.get(ident()) is None  # nothing at all was written
    assert kb.all() == []


def test_add_lesson_unserializable_config_rolls_back(tmp_path: Path) -> None:
    kb = open_kb(tmp_path)
    kb.register_session(ident(), session_id="s1")
    with pytest.raises(TypeError):
        kb.add_lesson(
            ident(), Lesson("l", "worked"), session_id="s1",
            best_config={"bad": object()}, best_metric=1.0,
        )
    recipe = kb.get(ident())
    assert recipe is not None
    assert recipe.what_worked == [] and recipe.best_metric is None
    assert [p["event"] for p in recipe.provenance] == ["session_registered"]


# --- "only if best" ----------------------------------------------------------------


def best_stack(kb: RecipeKB) -> tuple:
    """Return the best-known (config, metric, metric name, fingerprint) stored for the base identity."""
    recipe = kb.get(ident())
    assert recipe is not None
    return recipe.best_config, recipe.best_metric, recipe.metric_name, recipe.stack_fingerprint


def test_only_if_best_rule(tmp_path: Path) -> None:
    kb = open_kb(tmp_path)

    def offer(config: dict | None, metric: float | None, name: str | None = None, fingerprint: str | None = None) -> None:
        kb.add_lesson(ident(), Lesson("l", "worked"), session_id="s", best_config=config, best_metric=metric,
                      metric_name=name, stack_fingerprint=fingerprint)

    # config and metric must both be given
    offer({"name": "config only"}, None, "a", "fp-a")
    offer(None, 1.0, "b", "fp-b")
    assert best_stack(kb) == ({}, None, None, None)
    recipe = kb.get(ident())
    assert recipe is not None and len(recipe.what_worked) == 2  # the lessons themselves were still recorded

    # the first result is stored even when it is small
    offer({"name": "first"}, 10.0, "first", "fp-1")
    assert best_stack(kb) == ({"name": "first"}, 10.0, "first", "fp-1")

    # a worse result never overwrites the best stack ...
    offer({"name": "worse"}, 9.9, "worse", "fp-2")
    assert best_stack(kb) == ({"name": "first"}, 10.0, "first", "fp-1")
    # ... an equal one does ...
    offer({"name": "equal"}, 10.0, "equal", "fp-3")
    assert best_stack(kb) == ({"name": "equal"}, 10.0, "equal", "fp-3")
    # ... and a better one does.
    offer({"name": "better"}, 10.5, "better", "fp-4")
    assert best_stack(kb) == ({"name": "better"}, 10.5, "better", "fp-4")


# --- close_session -----------------------------------------------------------------


def test_close_session_writes_lessons_once_without_incrementing_sessions(tmp_path: Path) -> None:
    kb = open_kb(tmp_path)
    kb.register_session(ident(), session_id="s1")
    lessons = [Lesson("w", "worked", gain_pct=3.0), Lesson("f", "failed"), Lesson("p", "pitfall"), Lesson("g", "gap")]
    kb.close_session(ident(), session_id="s1", lessons=lessons,
                     best_config={"a": 1}, best_metric=3.0, metric_name="m", stack_fingerprint="fp")
    recipe = kb.get(ident())
    assert recipe is not None
    assert recipe.sessions == 1
    assert [(lesson.text, lesson.gain_pct) for lesson in recipe.what_worked] == [("w", 3.0)]
    assert [lesson.text for lesson in recipe.what_failed] == ["f"]
    assert [lesson.text for lesson in recipe.pitfalls] == ["p"]
    assert [lesson.text for lesson in recipe.remaining_gaps] == ["g"]
    assert (recipe.best_config, recipe.best_metric, recipe.metric_name, recipe.stack_fingerprint) == (
        {"a": 1}, 3.0, "m", "fp",
    )
    events = [p["event"] for p in recipe.provenance]
    assert events[0] == "session_registered"
    assert events[-1] == "session_closed" and events[1:-1] == ["lesson"] * len(lessons)
    assert all(p["session_id"] == "s1" for p in recipe.provenance)

    # an invalid lesson anywhere in the batch leaves the recipe untouched
    with pytest.raises(ValueError):
        kb.close_session(ident(), session_id="s1",
                         lessons=[Lesson("ok", "worked"), Lesson("bad", "nope")],
                         best_config={"b": 2}, best_metric=5.0)
    assert kb.get(ident()) == recipe

    # closing an identity that was never registered creates the row with zero sessions
    kb.close_session(ident(model="other"), session_id="s9", lessons=[Lesson("x", "gap")])
    fresh = kb.get(ident(model="other"))
    assert fresh is not None
    assert fresh.sessions == 0 and [lesson.text for lesson in fresh.remaining_gaps] == ["x"]
    assert [p["event"] for p in fresh.provenance] == ["lesson", "session_closed"]


def test_close_session_applies_only_if_best_once(tmp_path: Path) -> None:
    kb = open_kb(tmp_path)
    record(kb, ident(), 10.0, {"name": "first"})
    kb.close_session(ident(), session_id="s1", lessons=[Lesson("w", "worked"), Lesson("f", "failed")],
                     best_config={"name": "worse"}, best_metric=4.0, metric_name="worse")
    recipe = kb.get(ident())
    assert recipe is not None
    assert (recipe.best_config, recipe.best_metric, recipe.metric_name) == ({"name": "first"}, 10.0, None)
    assert len(recipe.what_worked) == 2 and len(recipe.what_failed) == 1


# --- persistence, layout, concurrency ---------------------------------------------


def test_data_survives_close_and_reopen(tmp_path: Path) -> None:
    path = tmp_path / "kb.sqlite"
    kb = RecipeKB(path)
    kb.register_session(ident(), session_id="s1")
    kb.add_lesson(ident(), Lesson("l", "pitfall", gain_pct=2.0, step="cache"), session_id="s1",
                  best_config={"block": 128, "flags": ["a", "b"], "nested": {"x": None}},
                  best_metric=12.5, metric_name="tok/s", stack_fingerprint="fp")
    expected = kb.get(ident())
    assert expected is not None
    kb.close()

    reopened = RecipeKB(path)
    assert reopened.get(ident()) == expected
    assert reopened.all() == [expected]
    hit = reopened.lookup(ident())
    assert hit is not None and hit.recipe == expected
    # reopening never resets anything
    reopened.register_session(ident(), session_id="s2")
    recipe = reopened.get(ident())
    assert recipe is not None and recipe.sessions == 2
    reopened.close()


def test_storage_layout(tmp_path: Path) -> None:
    path = tmp_path / "kb.sqlite"
    kb = RecipeKB(path)
    kb.register_session(ident(), session_id="s1")
    kb.close()

    conn = sqlite3.connect(path)
    try:
        tables = [name for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        assert len(tables) == 1
        (table,) = tables
        columns = [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]
        assert columns[: len(IDENTITY_FIELDS)] == list(IDENTITY_FIELDS)  # indexed identity columns ...
        assert {"recipe", "best_metric", "updated_unix"} <= set(columns)  # ... plus the JSON document
        assert [row[3] for row in conn.execute(f"PRAGMA table_info({table})")][: len(IDENTITY_FIELDS)] == [1] * len(IDENTITY_FIELDS)

        indexed: set[str] = set()
        for (index,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = ?", (table,)):
            indexed.update(row[2] for row in conn.execute(f"PRAGMA index_info({index})"))
        assert set(IDENTITY_FIELDS) <= indexed
        for _, dropped in LOOKUP_TIERS:  # every tier is an index-backed WHERE over the kept fields
            kept = [name for name in IDENTITY_FIELDS if name not in dropped]
            where = " AND ".join(f"{name} = ?" for name in kept)
            plan = " ".join(str(row[-1]) for row in conn.execute(
                f"EXPLAIN QUERY PLAN SELECT recipe FROM {table} WHERE {where}", ["x"] * len(kept)
            ))
            assert "SEARCH" in plan, plan

        (document,) = conn.execute(f"SELECT recipe FROM {table}").fetchone()
        assert json.loads(document)["identity"] == BASE
    finally:
        conn.close()


def test_concurrent_writers_serialize(tmp_path: Path) -> None:
    path = tmp_path / "kb.sqlite"
    instances = [RecipeKB(path) for _ in range(4)]
    errors: list[BaseException] = []

    def hammer(kb: RecipeKB) -> None:
        try:
            for _ in range(10):
                kb.register_session(ident(), session_id="t")
                kb.add_lesson(ident(), Lesson("concurrent", "gap"), session_id="t")
        except BaseException as exc:  # pragma: no cover - surfaced by the assertion below
            errors.append(exc)

    threads = [threading.Thread(target=hammer, args=(kb,)) for kb in instances]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    recipe = instances[0].get(ident())
    assert recipe is not None
    assert recipe.sessions == 40  # no lost update
    assert len(recipe.remaining_gaps) == 40
    assert len(recipe.provenance) == 80
    for kb in instances:
        kb.close()
