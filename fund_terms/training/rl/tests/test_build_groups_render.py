# SPDX-License-Identifier: Apache-2.0
"""Tool-call arguments are parsed into mappings before the chat template renders them (found in the local smoke run:
the Nemotron template calls ``.items()`` on them and raised on the served JSON string)."""
import json

import build_groups


def test_json_string_arguments_become_mappings_without_touching_the_row():
    messages = [
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": json.dumps({"id": "x"})}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "{}"},
    ]
    out = build_groups._arguments_as_mappings(messages)
    assert out[1]["tool_calls"][0]["function"]["arguments"] == {"id": "x"}
    assert isinstance(messages[1]["tool_calls"][0]["function"]["arguments"], str)
    assert out[0] is messages[0] and out[2] is messages[2]


def test_non_object_arguments_are_left_as_given():
    messages = [{"role": "assistant", "tool_calls": [{"function": {"name": "lookup", "arguments": "not json"}}]}]
    assert build_groups._arguments_as_mappings(messages)[0]["tool_calls"][0]["function"]["arguments"] == "not json"
