"""Packaged Ascend knowledge references for inference tuning.

``knowledge/ascend_kb.json`` holds method knowledge about the Ascend operator
self-evolution projects, the Ascend evaluation bases and the official Ascend
toolchain: what each one does, how it maps onto a tuning session, where it is
available and what its own authors report.

Rules this module keeps:

* knowledge only: no third-party code, model, dataset or skill is vendored;
* every number is author-reported by the cited source and was not reproduced
  here;
* ``verification`` records what was checked first-hand on the pack's ``updated``
  date; anything else is survey-derived and unverified;
* a reference never becomes a measurement: the coordinator still measures, and
  a backend's own speedup stays a hypothesis.

The module is standard-library only and performs no I/O beyond reading the
packaged file.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from .state import PHASES

KB_PATH = Path(__file__).parent / "knowledge" / "ascend_kb.json"
SCHEMA_VERSION = 1
CATEGORIES = ("operator-self-evolution", "evaluation-base", "official-toolchain")
LEVERS = ("config", "quantization", "speculative", "source_patch", "kernel")
_TEXT_FIELDS = ("name", "org", "summary", "use_in_rsi_ascend", "availability", "verification")
_LIST_FIELDS = ("mechanisms", "phases", "levers", "sources", "reported_results", "limits")
_ID = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_ASCII = re.compile(r"[a-z0-9]+")
_CJK = re.compile(r"[\u4e00-\u9fff]")


class AscendKBError(ValueError):
    """The packaged knowledge pack or a query is invalid."""


def _require(condition: object, message: str) -> None:
    if not condition:
        raise AscendKBError(message)


def _validate_entry(entry: object, index: int) -> dict:
    _require(isinstance(entry, dict), f"entries[{index}] must be an object")
    entry_id = entry.get("id")
    _require(isinstance(entry_id, str) and _ID.fullmatch(entry_id), f"entries[{index}] has an invalid id")
    for field in _TEXT_FIELDS:
        value = entry.get(field)
        _require(isinstance(value, str) and value.strip(), f"{entry_id}: {field} must be a nonempty string")
    _require(entry["category"] in CATEGORIES, f"{entry_id}: unknown category {entry['category']!r}")
    for field in _LIST_FIELDS:
        _require(isinstance(entry.get(field), list), f"{entry_id}: {field} must be a list")
    for phase in entry["phases"]:
        _require(phase in PHASES, f"{entry_id}: unknown phase {phase!r}")
    for lever in entry["levers"]:
        _require(lever in LEVERS, f"{entry_id}: unknown lever {lever!r}")
    for source in entry["sources"]:
        _require(isinstance(source, dict) and isinstance(source.get("url"), str) and source["url"].strip(),
                 f"{entry_id}: every source needs a url")
        _require(source.get("kind") in ("paper", "repo", "doc", "blog", "package", "platform", "page", "model"),
                 f"{entry_id}: unknown source kind")
    return entry


@lru_cache(maxsize=1)
def load_pack() -> dict:
    """Read and validate the packaged knowledge pack."""
    try:
        pack = json.loads(KB_PATH.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as error:
        raise AscendKBError(f"cannot read the packaged Ascend knowledge pack: {error}") from error
    _require(isinstance(pack, dict), "the knowledge pack must be an object")
    _require(pack.get("schema_version") == SCHEMA_VERSION, "unsupported knowledge pack schema_version")
    entries = pack.get("entries")
    _require(isinstance(entries, list) and entries, "the knowledge pack has no entries")
    validated = [_validate_entry(entry, index) for index, entry in enumerate(entries)]
    ids = [entry["id"] for entry in validated]
    _require(len(set(ids)) == len(ids), "duplicate entry id in the knowledge pack")
    return {**pack, "entries": validated}


def entries() -> tuple[dict, ...]:
    """Every packaged entry, in pack order."""
    return tuple(load_pack()["entries"])


def get(entry_id: str) -> dict:
    """One entry by id."""
    for entry in entries():
        if entry["id"] == entry_id:
            return entry
    raise AscendKBError(f"unknown Ascend knowledge entry: {entry_id!r}")


def _tokens(text: str) -> set[str]:
    lowered = text.lower()
    ascii_tokens = set(_ASCII.findall(lowered))
    cjk = _CJK.findall(text)
    bigrams = {"".join(pair) for pair in zip(cjk, cjk[1:])}
    return ascii_tokens | bigrams


def _score(entry: dict, query_tokens: set[str]) -> int:
    if not query_tokens:
        return 0
    strong = _tokens(" ".join((entry["id"], entry["name"])))
    medium = _tokens(" ".join((entry["category"], entry["org"], *entry["mechanisms"],
                               entry["use_in_rsi_ascend"])))
    weak = _tokens(" ".join((entry["summary"], entry["availability"], entry["verification"],
                             *entry["reported_results"], *entry["limits"])))
    return 3 * len(query_tokens & strong) + 2 * len(query_tokens & medium) + len(query_tokens & weak)


def _filter(values: list[dict], *, category: str | None, phase: str | None, lever: str | None) -> list[dict]:
    selected = list(values)
    if category is not None:
        if category not in CATEGORIES:
            raise AscendKBError(f"unknown category: {category!r}")
        selected = [entry for entry in selected if entry["category"] == category]
    if phase is not None:
        if phase not in PHASES:
            raise AscendKBError(f"unknown phase: {phase!r}")
        selected = [entry for entry in selected if phase in entry["phases"]]
    if lever is not None:
        if lever not in LEVERS:
            raise AscendKBError(f"unknown lever: {lever!r}")
        selected = [entry for entry in selected if lever in entry["levers"]]
    return selected


def search(
    query: str = "",
    *,
    category: str | None = None,
    phase: str | None = None,
    lever: str | None = None,
    limit: int | None = None,
) -> list[dict]:
    """Rank packaged entries for a query, optionally filtered by category, phase or lever.

    An empty query keeps every entry that passes the filters, ordered by id. A
    non-empty query keeps only entries that match at least one token, ordered by
    score and then by id, so the result is deterministic.
    """
    if not isinstance(query, str):
        raise AscendKBError("query must be a string")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise AscendKBError("limit must be a positive integer")
    selected = _filter(list(entries()), category=category, phase=phase, lever=lever)
    tokens = _tokens(query)
    if tokens:
        scored = [(entry, _score(entry, tokens)) for entry in selected]
        selected = [entry for entry, score in scored if score > 0]
        selected.sort(key=lambda entry: (-_score(entry, tokens), entry["id"]))
    else:
        selected.sort(key=lambda entry: entry["id"])
    return selected[:limit] if limit is not None else selected


def render(selected: list[dict] | tuple[dict, ...], *, max_chars: int = 2400) -> str:
    """Render entries as compact reference lines for a prompt or a report."""
    if type(max_chars) is not int or max_chars < 1:
        raise AscendKBError("max_chars must be a positive integer")
    blocks = []
    for entry in selected:
        sources = ", ".join(
            f"{source['url']} ({'verified ' + source['verified'] if source.get('verified') else 'unverified'})"
            for source in entry["sources"]
        ) or "no primary source"
        blocks.append(
            f"- {entry['name']} [{entry['category']}]\n"
            f"  availability: {entry['availability']}; verification: {entry['verification']}\n"
            f"  what: {entry['summary']}\n"
            f"  use: {entry['use_in_rsi_ascend']}\n"
            f"  sources: {sources}"
        )
    text = "\n".join(blocks)
    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + f"\n… ({len(text) - max_chars} more characters)"
    return text


def catalogue() -> str:
    """One line per packaged entry, for the planner's fixed instructions."""
    pack = load_pack()
    lines = [
        f"Ascend knowledge references packaged with rsi-ascend (updated {pack.get('updated')}).",
        "Each entry is method knowledge with its own sources; every number in it is author-reported "
        "and was not measured here. Run `rsi-ascend ascend-kb show <id>` for the full record.",
    ]
    lines.extend(f"- {entry['id']}: {entry['name']} [{entry['category']}]" for entry in entries())
    return "\n".join(lines)


def turn_section(
    *,
    phase: str,
    levers: tuple[str, ...] = (),
    query: str = "",
    limit: int = 4,
    max_chars: int = 2400,
) -> str:
    """The references worth showing for one turn; empty when nothing matches."""
    selected = search(query, phase=phase, limit=limit) if query else search(phase=phase, limit=limit)
    if not selected and levers:
        for lever in levers:
            selected = search(query, lever=lever, limit=limit)
            if selected:
                break
    return render(selected, max_chars=max_chars) if selected else ""


def command(args) -> None:
    """``rsi-ascend ascend-kb list|search|show``: print matching entries as JSON."""
    try:
        action = getattr(args, "ascend_kb_action", None)
        if action == "list":
            payload: object = search(category=getattr(args, "category", None))
        elif action == "search":
            payload = search(
                args.query,
                category=getattr(args, "category", None),
                phase=getattr(args, "phase", None),
                lever=getattr(args, "lever", None),
                limit=getattr(args, "limit", None),
            )
        elif action == "show":
            payload = get(args.entry_id)
        else:
            raise AscendKBError(f"unknown ascend-kb action: {action!r}")
    except AscendKBError as exc:
        raise SystemExit(f"invalid Ascend knowledge request: {exc}") from exc
    print(json.dumps(payload, ensure_ascii=False, indent=2))
