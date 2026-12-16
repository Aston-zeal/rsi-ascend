"""Packaged Ascend knowledge references (offline)."""

import json

import pytest

from rsi_ascend import ascend_kb
from rsi_ascend.ascend_kb import (
    CATEGORIES,
    AscendKBError,
    catalogue,
    entries,
    get,
    load_pack,
    render,
    search,
    turn_section,
)
from rsi_ascend.cli import main
from rsi_ascend.config import Config
from rsi_ascend.prompt import build_prompt, system_prompt
from rsi_ascend.state import SessionState
from rsi_ascend.time_budget import Budget

EXPECTED_IDS = {
    "cake",
    "sage",
    "evokernel",
    "forgekernel",
    "kernel-smith",
    "ascendoptimizer",
    "atrl",
    "agenticcann",
    "kernaut",
    "xlite-perf-optimizer-bundle",
    "cann-bench",
    "npukernelbench",
    "ascendgym",
    "cannbot",
    "msagent",
    "mindie-agent",
    "msmodeling-optix",
    "kg-tools",
}


def _state(phase="KERNEL"):
    return SessionState(session_id="s", created_unix=0.0, budget_minutes=60, phase=phase)


def _cfg(tmp_path, **knowledge):
    data = {"model": {"path": "m"}, "session": {"work_dir": str(tmp_path)}}
    if knowledge:
        data["knowledge"] = {"ascend": knowledge}
    return Config(data)


def test_pack_covers_every_named_project_and_category():
    pack = load_pack()
    assert pack["schema_version"] == 1 and pack["updated"]
    ids = {entry["id"] for entry in entries()}
    assert ids == EXPECTED_IDS
    assert {entry["category"] for entry in entries()} == set(CATEGORIES)
    for entry in entries():
        assert entry["sources"] or "not verified" in entry["verification"]
        assert entry["verification"]
        assert entry["use_in_rsi_ascend"]


def test_pack_states_that_numbers_are_author_reported():
    assert "author-reported" in load_pack()["note"]
    assert "not reproduced" in load_pack()["note"]


def test_empty_query_lists_everything_by_id():
    listed = search()
    assert [entry["id"] for entry in listed] == sorted(EXPECTED_IDS)
    assert search() == listed


@pytest.mark.parametrize(("query", "expected"), [
    ("adoption-aware credit assignment", "sage"),
    ("PSO service startup parameters", "msmodeling-optix"),
    ("hardware-anchored performance limit", "cann-bench"),
    ("host-side tiling", "ascendoptimizer"),
])
def test_search_ranks_the_right_entry_first(query, expected):
    assert search(query)[0]["id"] == expected


def test_search_filters_and_is_deterministic():
    operators = search(category="operator-self-evolution")
    assert {entry["id"] for entry in operators} == {
        "cake", "sage", "evokernel", "forgekernel", "kernel-smith", "ascendoptimizer",
        "atrl", "agenticcann", "kernaut", "xlite-perf-optimizer-bundle",
    }
    assert search(phase="PRELUDE") == search(phase="PRELUDE")
    assert all("KERNEL" in entry["phases"] for entry in search(phase="KERNEL"))
    assert [entry["id"] for entry in search(lever="kernel", limit=3)] == sorted(
        entry["id"] for entry in search(lever="kernel")
    )[:3]


@pytest.mark.parametrize("kwargs", [
    {"category": "nonsense"},
    {"phase": "NOT_A_PHASE"},
    {"lever": "nonsense"},
    {"limit": 0},
    {"limit": True},
])
def test_search_rejects_invalid_filters(kwargs):
    with pytest.raises(AscendKBError):
        search(**kwargs)


def test_search_rejects_a_non_string_query():
    with pytest.raises(AscendKBError):
        search(123)


def test_get_returns_one_entry_and_rejects_unknown_ids():
    assert get("cannbot")["category"] == "official-toolchain"
    with pytest.raises(AscendKBError, match="unknown Ascend knowledge entry"):
        get("absent")


def test_render_is_bounded_and_keeps_sources_and_verification():
    text = render(search(phase="KERNEL", limit=2))
    assert "sources:" in text and "verification:" in text and "availability:" in text
    assert "https://" in text
    bounded = render(entries(), max_chars=200)
    assert len(bounded) <= 200 + 40 and "more characters" in bounded
    with pytest.raises(AscendKBError):
        render(entries(), max_chars=0)


def test_catalogue_lists_every_id_once():
    text = catalogue()
    for entry_id in EXPECTED_IDS:
        assert text.count(f"- {entry_id}:") == 1
    assert "author-reported" in text


def test_turn_section_follows_the_phase_and_levers():
    kernel = turn_section(phase="KERNEL", limit=3)
    assert kernel and "KERNEL" not in kernel.splitlines()[0]
    assert turn_section(phase="CYCLE_END") == ""
    fallback = turn_section(phase="CYCLE_END", levers=("kernel",), limit=2)
    assert fallback and len(fallback.splitlines()) >= 5


def test_system_prompt_includes_the_catalogue_only_when_enabled(tmp_path):
    assert "Ascend knowledge references packaged with rsi-ascend" in system_prompt(_cfg(tmp_path))
    disabled = system_prompt(_cfg(tmp_path, enabled=False))
    assert "Ascend knowledge references packaged with rsi-ascend" not in disabled


def test_build_prompt_adds_a_bounded_reference_section(tmp_path):
    cfg = _cfg(tmp_path)
    state = _state("KERNEL")
    prompt = build_prompt(state, cfg, Budget(cfg, state), [])
    assert "Ascend knowledge references (author-reported, not measured here)" in prompt
    assert "https://" in prompt
    quiet = _cfg(tmp_path, enabled=False)
    assert "Ascend knowledge references (author-reported" not in build_prompt(
        _state("KERNEL"), quiet, Budget(quiet, state), []
    )
    limited = _cfg(tmp_path, max_entries=1)
    section = build_prompt(_state("KERNEL"), limited, Budget(limited, state), [])
    assert section.count("  what: ") == 1


def test_cli_lists_searches_and_shows_entries(capsys):
    assert main(["ascend-kb", "list", "--category", "evaluation-base"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert {entry["id"] for entry in listed} == {"cann-bench", "npukernelbench", "ascendgym"}
    assert main(["ascend-kb", "search", "Speedup-Token Score"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["id"] == "ascendgym"
    assert main(["ascend-kb", "search", "--phase", "PRELUDE", "--limit", "2"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 2
    assert main(["ascend-kb", "show", "kernaut"]) == 0
    assert json.loads(capsys.readouterr().out)["availability"].startswith("none found")
    with pytest.raises(SystemExit) as invalid:
        main(["ascend-kb", "show", "absent"])
    assert "invalid Ascend knowledge request" in invalid.value.code


def test_packaged_file_is_shipped_next_to_the_module():
    assert ascend_kb.KB_PATH.is_file()
    assert ascend_kb.KB_PATH.parent.name == "knowledge"
