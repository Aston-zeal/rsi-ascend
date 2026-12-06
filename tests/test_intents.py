"""Tests for the typed intent protocol."""

import json

import pytest

from rsi_ascend.intents import (
    STATUS_EMPTY,
    STATUS_INVALID,
    STATUS_OK,
    Intent,
    apply_explore_config,
    harvest_intents,
    touched_names,
    validate_payload,
)

ENVELOPE = {
    "intents": [
        {
            "intent_type": "explore_config",
            "payload": {"name": "a", "set_args": {"max_num_seqs": 256}, "reason": "more concurrency"},
        },
        {"intent_type": "remember", "payload": {"notes": ["eager mode is slow here"]}},
    ]
}


def test_plain_envelope():
    result = harvest_intents(json.dumps(ENVELOPE))
    assert result.status == STATUS_OK and result.ok
    assert [i.type for i in result.intents] == ["explore_config", "remember"]
    assert result.intents[0].payload["set_args"] == {"max_num_seqs": 256}


def test_envelope_in_code_fence_with_prose():
    text = "I think the next step is concurrency.\n```json\n" + json.dumps(ENVELOPE) + "\n```\nThat should help."
    result = harvest_intents(text)
    assert result.ok and len(result.intents) == 2


def test_last_envelope_wins_when_example_is_quoted_first():
    example = {"intents": [{"intent_type": "finish", "payload": {"reason": "example only"}}]}
    text = "Schema example: " + json.dumps(example) + "\n\nMy answer:\n" + json.dumps(ENVELOPE)
    result = harvest_intents(text)
    assert result.ok and result.intents[0].type == "explore_config"


def test_single_intent_object_is_accepted():
    result = harvest_intents('{"intent_type": "rebaseline", "payload": null}')
    assert result.ok and result.intents[0].type == "rebaseline" and result.intents[0].payload == {}


def test_empty_intents_list_is_not_a_successful_turn():
    result = harvest_intents('{"intents": []}')
    assert result.status == STATUS_EMPTY and not result.ok


def test_garbage_is_invalid():
    assert harvest_intents("").status == STATUS_INVALID
    assert harvest_intents("I would raise max-num-seqs.").status == STATUS_INVALID
    assert harvest_intents('{"intents": "finish"}').status == STATUS_INVALID


def test_non_object_items_are_ignored_with_detail():
    text = json.dumps({"intents": ["finish", {"intent_type": "finish", "payload": {}}]})
    result = harvest_intents(text)
    assert result.ok and len(result.intents) == 1 and "ignored" in result.detail


def test_validate_payload_reports_shape_problems():
    bad = Intent("explore_config", {"set_args": "max-num-seqs"})
    assert any("set_args must be an object" in p for p in validate_payload(bad))
    empty = Intent("explore_config", {"name": "nothing"})
    assert any("changes nothing" in p for p in validate_payload(empty))
    patch = Intent("patch_source", {"instruction": ""})
    assert validate_payload(patch) == ["instruction must be a non-empty string"]
    kernel = Intent("delegate_kernel", {"kernel": "x", "backend": "bogus"})
    assert any("backend must be" in p for p in validate_payload(kernel))


def test_remember_notes_are_bounded():
    too_many = Intent("remember", {"notes": ["n"] * 21})
    assert any("at most 20" in p for p in validate_payload(too_many))
    assert validate_payload(Intent("remember", {"notes": ["ok"]})) == []


def test_apply_explore_config_is_pure_and_normalizes_keys():
    stack = {"serve_args": {"max-num-seqs": 128}, "additional_config": {}, "env": {"A": "1"}}
    payload = {
        "set_args": {"max_num_seqs": 256, "enable_prefix_caching": True},
        "remove_args": ["max-model-len"],
        "set_additional": {"ascend_compilation_config": {"enable_static_kernel": True}},
        "set_env": {"TASK_QUEUE_ENABLE": 2},
        "unset_env": ["A"],
    }
    result = apply_explore_config(stack, payload)
    assert stack["serve_args"] == {"max-num-seqs": 128}
    assert result["serve_args"] == {"max-num-seqs": 256, "enable-prefix-caching": True}
    assert result["env"] == {"TASK_QUEUE_ENABLE": 2}
    assert result["additional_config"] == {"ascend_compilation_config": {"enable_static_kernel": True}}


def test_touched_names_covers_every_bucket():
    names = touched_names({"set_args": {"max_num_seqs": 1}, "unset_env": ["X"], "remove_additional": ["k"]})
    assert names == ["max-num-seqs", "k", "X"]


@pytest.mark.parametrize("text", ['{"intents": [{"intent_type": 5}]}', "not json at all"])
def test_invalid_envelopes(text):
    assert harvest_intents(text).status == STATUS_INVALID
