# SPDX-License-Identifier: Apache-2.0
"""Focused tests for the rollout collection: request shapes, history, resumption, CLI wiring."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx  # noqa: E402

import collect_rollouts  # noqa: E402

PROMPT = """[CONTEXTO REGULATÓRIO]
# Ruleset t@2026-01-01

[redação aplicável à data de revisão | versão: v1]

[r-1] Um fundo deve cobrar taxa justa.

[DOCUMENTO]
[c-1] O fundo paga o resgate em D+0.

Data de revisão: 2026-01-15"""

GOLD = {"overall": "approvable", "findings": []}


def make_case(case_id="case-1", prompt=PROMPT, split="train"):
    return {
        "id": case_id,
        "split": split,
        "country": "BR",
        "review_date": "2026-01-15",
        "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": json.dumps(GOLD)}],
    }


def tool_call_message(argument_id="r-1"):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call-1",
                "type": "function",
                "function": {"name": "lookup", "arguments": json.dumps({"id": argument_id})},
            }
        ],
    }


def handler_for(state, fail_marker=None):
    def handle(request):
        body = json.loads(request.content)
        state["requests"].append((str(request.url), body))
        prompt = body["messages"][0]["content"]
        if fail_marker is not None and fail_marker in prompt:
            return httpx.Response(500, json={"error": "boom"})
        if isinstance(body.get("tool_choice"), dict):
            return httpx.Response(
                200,
                json={"choices": [{"message": tool_call_message(), "finish_reason": "tool_calls"}]},
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "FINAL"}, "finish_reason": "stop"}]},
        )

    return handle


def client_for(state, fail_marker=None):
    return httpx.Client(
        base_url="http://test.local/v1",
        transport=httpx.MockTransport(handler_for(state, fail_marker)),
    )


def test_collect_case_shapes_the_requests_and_the_history():
    state = {"requests": []}
    result = collect_rollouts.collect_case(client_for(state), make_case(), model="m")

    assert set(result) == {"case_id", "stratum", "prompt", "completions", "finish_reasons", "lookup_hit", "model",
                           "chat_template_kwargs"}
    assert result["chat_template_kwargs"] == {"enable_thinking": False}
    assert result["case_id"] == "case-1" and result["stratum"] == "clean" and result["model"] == "m"
    assert result["completions"] == ["FINAL"] * 4
    assert result["finish_reasons"] == ["stop"] * 4
    assert result["lookup_hit"] is True
    assert len(result["prompt"]) == 3
    assert result["prompt"][0] == {"role": "user", "content": PROMPT}
    assert result["prompt"][1]["content"] == ""
    assert result["prompt"][1]["tool_calls"][0]["id"] == "call-1"
    assert result["prompt"][2]["role"] == "tool" and result["prompt"][2]["tool_call_id"] == "call-1"
    assert json.loads(result["prompt"][2]["content"])["text"] == "Um fundo deve cobrar taxa justa."

    assert len(state["requests"]) == 5
    lookup_url, lookup = state["requests"][0]
    assert lookup_url == "http://test.local/v1/chat/completions"
    assert lookup["tool_choice"] == {"type": "function", "function": {"name": "lookup"}}
    assert lookup["temperature"] == 0 and lookup["max_tokens"] == 512
    assert lookup["tools"][0]["function"]["name"] == "lookup"
    assert all(body["chat_template_kwargs"] == {"enable_thinking": False} for _, body in state["requests"])
    for _, sampled in state["requests"][1:]:
        assert sampled["tool_choice"] == "none"
        assert sampled["n"] == 1
        assert sampled["messages"] == result["prompt"]
        assert (sampled["temperature"], sampled["top_p"], sampled["max_tokens"]) == (1.0, 1.0, 6144)


def test_sampling_parameters_and_group_size_are_honoured():
    state = {"requests": []}
    result = collect_rollouts.collect_case(
        client_for(state), make_case(), model="m", group_size=2, temperature=0.7, top_p=0.9, max_tokens=99
    )
    assert len(result["completions"]) == 2
    assert len(state["requests"]) == 3
    _, sampled = state["requests"][1]
    assert (sampled["temperature"], sampled["top_p"], sampled["max_tokens"]) == (0.7, 0.9, 99)


def test_a_lookup_miss_is_recorded():
    state = {"requests": []}

    def handle(request):
        body = json.loads(request.content)
        if isinstance(body.get("tool_choice"), dict):
            return httpx.Response(
                200, json={"choices": [{"message": tool_call_message("absent"), "finish_reason": "tool_calls"}]}
            )
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "x"}}]})

    client = httpx.Client(base_url="http://test.local/v1", transport=httpx.MockTransport(handle))
    result = collect_rollouts.collect_case(client, make_case(), model="m", group_size=1)
    assert result["lookup_hit"] is False
    assert json.loads(result["prompt"][2]["content"])["error"] == "not_found"


def test_no_tool_call_raises():
    def handle(request):
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "hi"}}]})

    client = httpx.Client(base_url="http://test.local/v1", transport=httpx.MockTransport(handle))
    try:
        collect_rollouts.collect_case(client, make_case(), model="m")
    except collect_rollouts.NoLookupCall:
        return
    raise AssertionError("NoLookupCall not raised")


def write_cases(path, cases):
    path.write_text("".join(json.dumps(case) + "\n" for case in cases), encoding="utf-8")


def test_run_resumes_and_records_failures(tmp_path):
    cases_path = tmp_path / "cases.jsonl"
    out_path = tmp_path / "out" / "rollouts.jsonl"
    write_cases(cases_path, [make_case("case-1"), make_case("case-2", prompt=PROMPT + "\nFAIL")])

    state = {"requests": []}
    first = collect_rollouts.run(
        cases_path,
        out_path,
        base_url="http://test.local/v1",
        model="m",
        revision="r1",
        n_cases=2,
        seed=0,
        group_size=2,
        client=client_for(state, fail_marker="FAIL"),
    )
    assert first == {"selected": 2, "done_before": 0, "written": 1, "failed": 1}
    assert [json.loads(line)["case_id"] for line in out_path.read_text().splitlines()] == ["case-1"]
    errors = [json.loads(line) for line in Path(f"{out_path}.errors.jsonl").read_text().splitlines()]
    assert errors[0]["case_id"] == "case-2" and "500" in errors[0]["error"]

    second = collect_rollouts.run(
        cases_path,
        out_path,
        base_url="http://test.local/v1",
        model="m",
        revision="r1",
        n_cases=2,
        seed=0,
        group_size=2,
        client=client_for({"requests": []}),
    )
    assert second == {"selected": 2, "done_before": 1, "written": 1, "failed": 0}
    assert len(out_path.read_text().splitlines()) == 2


def test_run_only_selects_train_cases(tmp_path):
    cases_path = tmp_path / "cases.jsonl"
    out_path = tmp_path / "rollouts.jsonl"
    write_cases(cases_path, [make_case("held-out", split="validation"), make_case("case-1")])
    result = collect_rollouts.run(
        cases_path,
        out_path,
        base_url="http://test.local/v1",
        model="m",
        revision="r1",
        n_cases=5,
        seed=0,
        group_size=1,
        client=client_for({"requests": []}),
    )
    assert result["selected"] == 1
    assert json.loads(out_path.read_text())["case_id"] == "case-1"


def test_main_builds_the_client_and_calls_run(tmp_path, monkeypatch):
    captured = {}

    class FakeClient:
        def __init__(self, **kwargs):
            captured["client"] = kwargs

        def close(self):
            captured["closed"] = True

    def fake_run(cases_path, out_path, **kwargs):
        captured["run"] = {"cases_path": cases_path, "out_path": out_path, **kwargs}
        return {"selected": 1, "done_before": 0, "written": 1, "failed": 0}

    monkeypatch.setattr(collect_rollouts.httpx, "Client", FakeClient)
    monkeypatch.setattr(collect_rollouts, "run", fake_run)
    monkeypatch.setenv("RL_TEST_KEY", "secret")

    exit_code = collect_rollouts.main([
        "--cases", str(tmp_path / "cases.jsonl"),
        "--out", str(tmp_path / "out.jsonl"),
        "--base-url", "http://host.local/v1",
        "--model", "m",
        "--n-cases", "3",
        "--seed", "7",
        "--group-size", "2",
        "--temperature", "0.5",
        "--top-p", "0.8",
        "--revision", "ckpt-3",
        "--max-tokens", "64",
        "--api-key-env", "RL_TEST_KEY",
    ])

    assert exit_code == 0
    assert captured["client"]["base_url"] == "http://host.local/v1"
    assert captured["client"]["headers"] == {"Authorization": "Bearer secret"}
    assert captured["closed"] is True
    assert captured["run"]["base_url"] == "http://host.local/v1"
    assert captured["run"]["client"].__class__ is FakeClient
    assert (captured["run"]["n_cases"], captured["run"]["seed"]) == (3, 7)
    assert (captured["run"]["group_size"], captured["run"]["temperature"], captured["run"]["max_tokens"]) == (2, 0.5, 64)
    assert (captured["run"]["top_p"], captured["run"]["revision"]) == (0.8, "ckpt-3")


def test_reasoning_from_the_server_is_an_error_not_a_dropped_field():
    def handle_final_with_reasoning(request):
        body = json.loads(request.content)
        if isinstance(body.get("tool_choice"), dict):
            return httpx.Response(200, json={"choices": [{"message": tool_call_message(), "finish_reason": "tool_calls"}]})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "FINAL", "reasoning_content": "r"},
                               "finish_reason": "stop"}]},
        )

    client = httpx.Client(base_url="http://test.local/v1", transport=httpx.MockTransport(handle_final_with_reasoning))
    try:
        collect_rollouts.collect_case(client, make_case(), model="m", group_size=1)
    except RuntimeError as exc:
        assert "reasoning_content" in str(exc)
        return
    raise AssertionError("reasoning was dropped instead of rejected")


def test_a_resume_with_another_revision_is_refused(tmp_path):
    cases_path = tmp_path / "cases.jsonl"
    out_path = tmp_path / "rollouts.jsonl"
    write_cases(cases_path, [make_case("case-1")])
    kwargs = dict(base_url="http://test.local/v1", model="m", n_cases=1, seed=0, group_size=1)
    collect_rollouts.run(cases_path, out_path, revision="ckpt-a", client=client_for({"requests": []}), **kwargs)
    manifest = json.loads(Path(f"{out_path}.manifest.json").read_text())
    assert manifest["case_ids"] == ["case-1"] and manifest["revision"] == "ckpt-a"
    assert len(manifest["prompt_sha256"]["case-1"]) == 64
    try:
        collect_rollouts.run(cases_path, out_path, revision="ckpt-b", client=client_for({"requests": []}), **kwargs)
    except collect_rollouts.ManifestMismatch as exc:
        assert "revision" in str(exc)
        return
    raise AssertionError("ManifestMismatch not raised")
