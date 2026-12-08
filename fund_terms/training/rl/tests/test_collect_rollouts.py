import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

import collect_rollouts as cr
from conftest import FINAL_VARIANTS, RL_DIR, make_case, make_cases, read_jsonl, write_jsonl


def ids(sel):
    return [c["id"] for c in sel]


def kinds(sel):
    return [cr.stratum(c) for c in sel]


# ------------------------------------------------------------------ stratum/select

def test_stratum(clean_case, conflict_case, missing_case):
    assert cr.stratum(clean_case) == "clean"
    assert cr.stratum(conflict_case) == "conflict"
    assert cr.stratum(missing_case) == "missing_evidence"


def test_stratum_mixed_findings_is_missing_evidence(conflict_case):
    g = json.loads(conflict_case["messages"][1]["content"])
    g["findings"].append({"type": "insufficient_information", "provision_ids": []})
    conflict_case["messages"][1]["content"] = json.dumps(g)
    assert cr.stratum(conflict_case) == "missing_evidence"


def test_select_only_train_and_balanced(cases):
    sel = cr.select_cases(cases, 6, seed=0)
    assert len(sel) == 6 and all(c["split"] == "train" for c in sel)
    assert sorted(kinds(sel)) == ["clean"] * 2 + ["conflict"] * 2 + ["missing_evidence"] * 2


@pytest.mark.parametrize("n,expect", [(7, (3, 2, 2)), (4, (2, 1, 1)), (5, (2, 2, 1)), (1, (1, 0, 0))])
def test_select_remainder_order(cases, n, expect):
    sel = cr.select_cases(cases, n, seed=3)
    k = kinds(sel)
    assert (k.count("clean"), k.count("conflict"), k.count("missing_evidence")) == expect


def test_select_short_stratum_yields_share(cases):
    pool = [make_case("clean-0", "clean")] + [make_case(f"cf-{i}", "conflict") for i in range(5)] \
        + [make_case(f"me-{i}", "missing_evidence") for i in range(5)]
    k = kinds(cr.select_cases(pool, 9, seed=1))
    assert (k.count("clean"), k.count("conflict"), k.count("missing_evidence")) == (1, 4, 4)


def test_select_deterministic_and_seed_sensitive():
    pool = make_cases(per_stratum=8)
    a = ids(cr.select_cases(pool, 6, seed=5))
    assert a == ids(cr.select_cases(pool, 6, seed=5))
    assert len({tuple(sorted(ids(cr.select_cases(pool, 6, seed=s)))) for s in range(8)}) > 1


def test_select_more_than_available_returns_all_train(cases):
    assert len(cr.select_cases(cases, 100, seed=0)) == 13 or len(cr.select_cases(cases, 100, seed=0)) == 12 + 1


# ------------------------------------------------------------------------ collect_case

def client_for(server):
    return httpx.Client(base_url=server.base_url + "/", timeout=30)


class _Reply:
    """The part of an httpx response the collector uses."""

    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


class FinalsClient:
    """Forward lookups to the mock server and answer every final sample with one canned message."""

    def __init__(self, inner, message):
        self.inner = inner
        self.base_url = inner.base_url
        self.message = message

    def post(self, url, json=None):
        if (json or {}).get("tool_choice") == "none":
            return _Reply({"choices": [{"index": 0, "message": dict(self.message), "finish_reason": "stop"}]})
        return self.inner.post(url, json=json)


def run_kwargs(server, **overrides):
    kwargs = dict(base_url=server.base_url, model="mock-model", revision="r1", n_cases=3, seed=0, group_size=2)
    kwargs.update(overrides)
    return kwargs


def test_collect_case_flow_and_requests(mock_server, conflict_case):
    with client_for(mock_server) as cl:
        out = cr.collect_case(cl, conflict_case, model="mock-model", group_size=3, temperature=0.7, max_tokens=999, top_p=0.9)
    assert out["case_id"] == "conflict-x" and out["stratum"] == "conflict"
    assert out["model"] == "mock-model" and out["lookup_hit"] is True
    assert len(out["completions"]) == 3 and len(out["finish_reasons"]) == 3
    assert all(isinstance(c, str) for c in out["completions"])
    p = out["prompt"]
    assert [m["role"] for m in p] == ["user", "assistant", "tool"]
    assert p[0]["content"] == conflict_case["messages"][0]["content"]
    assert p[1]["content"] == "" and p[1]["tool_calls"][0]["function"]["name"] == "lookup"
    assert p[2]["tool_call_id"] == p[1]["tool_calls"][0]["id"]
    assert json.loads(p[2]["content"])["found"] is True

    assert len(mock_server.requests) == 1 + 3
    first = mock_server.lookups()
    assert len(first) == 1
    b = first[0]["body"]
    assert b["tool_choice"] == {"type": "function", "function": {"name": "lookup"}}
    assert b["temperature"] == 0 and b["max_tokens"] == 512 and b["model"] == "mock-model"
    assert [m["role"] for m in b["messages"]] == ["user"]
    assert b["tools"][0]["function"]["name"] == "lookup"

    finals = mock_server.finals()
    assert len(finals) == 3
    for r in finals:
        b = r["body"]
        assert b.get("n", 1) == 1 and b["temperature"] == 0.7 and b["max_tokens"] == 999 and b["top_p"] == 0.9
        assert [m["role"] for m in b["messages"]] == ["user", "assistant", "tool"]
        assert b["tools"][0]["function"]["name"] == "lookup"
    # The mock server answers the k-th sample of a prompt with FINAL_VARIANTS[k], so request order shows here.
    assert out["completions"] == [variant() for variant in FINAL_VARIANTS[:3]]
    assert len(set(out["completions"])) == 3
    assert out["chat_template_kwargs"] == {"enable_thinking": False}
    assert len({json.dumps(r["body"]["messages"], sort_keys=True) for r in finals}) == 1


def test_every_request_asks_for_thinking_off(mock_server, conflict_case):
    with client_for(mock_server) as cl:
        cr.collect_case(cl, conflict_case, model="mock-model", group_size=2)
    assert len(mock_server.requests) == 3
    for request in mock_server.requests:
        assert request["body"]["chat_template_kwargs"] == cr.THINKING_KWARGS == {"enable_thinking": False}


def test_collect_case_unknown_id_records_miss(mock_server):
    case = make_case("miss-1", "conflict", extra_doc="LOOKUP_UNKNOWN")
    with client_for(mock_server) as cl:
        out = cr.collect_case(cl, case, model="m", group_size=2)
    assert out["lookup_hit"] is False
    assert json.loads(out["prompt"][2]["content"]) == {"found": False, "id": "does-not-exist", "error": "not_found"}
    assert len(out["completions"]) == 2


def test_collect_case_no_lookup_call_raises(mock_server):
    case = make_case("nt-1", "conflict", extra_doc="NO_TOOL")
    with client_for(mock_server) as cl, pytest.raises(cr.NoLookupCall):
        cr.collect_case(cl, case, model="m", group_size=2)
    assert mock_server.finals() == []


# ----------------------------------------------------------------------------- run

def small_cases(tmp_path, extra=()):
    rows = [make_case("clean-0", "clean"), make_case("conflict-0", "conflict"),
            make_case("missing-0", "missing_evidence"), make_case("val-0", "conflict", split="validation"), *extra]
    p = tmp_path / "cases.jsonl"
    write_jsonl(p, rows)
    return p


def test_run_writes_one_line_per_case(tmp_path, mock_server):
    cp, out = small_cases(tmp_path), tmp_path / "out" / "r.jsonl"
    out.parent.mkdir()
    res = cr.run(cp, out, base_url=mock_server.base_url, model="m", revision="r1", n_cases=3, seed=0, group_size=2)
    assert res == {"selected": 3, "done_before": 0, "written": 3, "failed": 0}
    rows = read_jsonl(out)
    assert sorted(r["case_id"] for r in rows) == ["clean-0", "conflict-0", "missing-0"]
    assert all(len(r["completions"]) == 2 for r in rows)
    assert not (tmp_path / "out" / "r.jsonl.errors.jsonl").exists() or read_jsonl(str(out) + ".errors.jsonl") == []


def test_run_is_resumable_no_duplicates(tmp_path, mock_server):
    cp, out = small_cases(tmp_path), tmp_path / "r.jsonl"
    kw = dict(base_url=mock_server.base_url, model="m", revision="r1", n_cases=3, seed=0, group_size=2)
    cr.run(cp, out, **kw)
    before = out.read_text()
    n_req = len(mock_server.requests)
    res = cr.run(cp, out, **kw)
    assert res == {"selected": 3, "done_before": 3, "written": 0, "failed": 0}
    assert out.read_text() == before and len(mock_server.requests) == n_req
    assert len({r["case_id"] for r in read_jsonl(out)}) == 3


def test_run_resumes_partial_file(tmp_path, mock_server):
    cp, out = small_cases(tmp_path), tmp_path / "r.jsonl"
    kw = dict(base_url=mock_server.base_url, model="m", revision="r1", seed=0, group_size=2)
    cr.run(cp, out, n_cases=3, **kw)
    lines = out.read_text().splitlines()
    out.write_text(lines[0] + "\n")
    # what a run killed mid-way leaves: the digest is only recorded when a run ends (a digest that no longer matches the
    # rows is refused, tests/test_round5.py)
    manifest = Path(f"{out}.manifest.json")
    recorded = json.loads(manifest.read_text())
    manifest.write_text(json.dumps({k: v for k, v in recorded.items() if k not in cr.MUTABLE_MANIFEST_KEYS}))
    res = cr.run(cp, out, n_cases=3, **kw)
    assert res["done_before"] == 1 and res["written"] == 2
    assert len(read_jsonl(out)) == 3


def test_run_failure_isolation(tmp_path, mock_server):
    cp = tmp_path / "c.jsonl"
    write_jsonl(cp, [make_case("clean-0", "clean"), make_case("conflict-0", "conflict", extra_doc="FAIL_ME"),
                     make_case("missing-0", "missing_evidence", extra_doc="NO_TOOL")])
    out = tmp_path / "r.jsonl"
    res = cr.run(cp, out, base_url=mock_server.base_url, model="m", revision="r1", n_cases=3, seed=0, group_size=2)
    assert res == {"selected": 3, "done_before": 0, "written": 1, "failed": 2}
    assert [r["case_id"] for r in read_jsonl(out)] == ["clean-0"]
    errs = read_jsonl(str(out) + ".errors.jsonl")
    assert sorted(e["case_id"] for e in errs) == ["conflict-0", "missing-0"]
    assert all(e["error"] for e in errs)


def test_run_sends_bearer_header(tmp_path, mock_server):
    cp = small_cases(tmp_path)
    cr.run(cp, tmp_path / "r.jsonl", base_url=mock_server.base_url, model="m", revision="r1", n_cases=1, seed=0, group_size=1, api_key="sekret")
    assert mock_server.requests
    assert all(r["headers"].get("Authorization") == "Bearer sekret" for r in mock_server.requests)


def test_run_accepts_injected_client(tmp_path, mock_server):
    cp = small_cases(tmp_path)
    with client_for(mock_server) as cl:
        res = cr.run(cp, tmp_path / "r.jsonl", base_url=mock_server.base_url, model="m", revision="r1", n_cases=1, seed=0, group_size=1, client=cl)
    assert res["written"] == 1


def test_cli(tmp_path, mock_server):
    cp, out = small_cases(tmp_path), tmp_path / "cli.jsonl"
    env = dict(os.environ, MOCK_KEY="k123")
    r = subprocess.run([sys.executable, "collect_rollouts.py", "--cases", str(cp), "--out", str(out),
                        "--base-url", mock_server.base_url, "--model", "m", "--revision", "r1", "--n-cases", "3", "--seed", "0",
                        "--group-size", "2", "--temperature", "0.5", "--max-tokens", "100",
                        "--api-key-env", "MOCK_KEY"], cwd=RL_DIR, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert len(read_jsonl(out)) == 3
    assert all(q["headers"].get("Authorization") == "Bearer k123" for q in mock_server.requests)
    assert {q["body"]["temperature"] for q in mock_server.finals()} == {0.5}


# ------------------------------------------------------------------ the served boundary

def test_reasoning_in_a_final_sample_records_the_case_as_failed(tmp_path, mock_server):
    cp, out = small_cases(tmp_path), tmp_path / "r.jsonl"
    with client_for(mock_server) as cl:
        res = cr.run(cp, out, **run_kwargs(mock_server, n_cases=1, client=FinalsClient(
            cl, {"role": "assistant", "content": "answer", "reasoning_content": "hidden chain"})))
    assert res == {"selected": 1, "done_before": 0, "written": 0, "failed": 1}
    assert read_jsonl(out) == []
    errs = read_jsonl(str(out) + ".errors.jsonl")
    assert [e["case_id"] for e in errs] == ["clean-0"]
    assert "reasoning_content" in errs[0]["error"]


def test_reasoning_in_the_lookup_turn_records_the_case_as_failed(mock_server):
    class LookupReasoning:
        base_url = mock_server.base_url

        def post(self, url, json=None):
            if isinstance((json or {}).get("tool_choice"), dict):
                return _Reply({"choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                    "role": "assistant", "content": None, "reasoning": "thinking",
                    "tool_calls": [{"id": "c1", "type": "function",
                                    "function": {"name": "lookup", "arguments": '{"id": "r-1"}'}}]}}]})
            raise AssertionError("no final sample may follow a rejected lookup turn")

    with pytest.raises(RuntimeError, match="lookup"):
        cr.collect_case(LookupReasoning(), make_case("rs-1", "clean"), model="m", group_size=1)


def test_inline_think_block_in_a_final_records_the_case_as_failed(tmp_path, mock_server):
    cp, out = small_cases(tmp_path), tmp_path / "r.jsonl"
    with client_for(mock_server) as cl:
        res = cr.run(cp, out, **run_kwargs(mock_server, n_cases=1, client=FinalsClient(
            cl, {"role": "assistant", "content": "<think>why</think> answer"})))
    assert res["written"] == 0 and res["failed"] == 1
    assert "<think>" in read_jsonl(str(out) + ".errors.jsonl")[0]["error"]


# ------------------------------------------------------------------------ the manifest

def manifest_of(out):
    return json.loads(Path(f"{out}.manifest.json").read_text())


def test_cli_collects_frozen_prefix_in_file_order(tmp_path, mock_server):
    cp, out = small_cases(tmp_path), tmp_path / "r.jsonl"
    case_ids = tmp_path / "ordered.txt"
    raw = b"missing-0\r\nclean-0\r\nconflict-0"
    case_ids.write_bytes(raw)
    pinned = cr.file_sha256(cp)
    result = subprocess.run(
        [sys.executable, "collect_rollouts.py", "--cases", str(cp), "--out", str(out),
         "--case-ids", str(case_ids), "--cases-sha256", pinned, "--base-url", mock_server.base_url,
         "--model", "m", "--revision", "r1", "--n-cases", "2", "--seed", "0", "--group-size", "1"],
        cwd=RL_DIR, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    expected_ids = ["missing-0", "clean-0"]
    assert [row["case_id"] for row in read_jsonl(out)] == expected_ids
    assert manifest_of(out)["case_ids"] == expected_ids
    assert manifest_of(out)["case_ids_sha256"] == hashlib.sha256(raw).hexdigest()
    assert manifest_of(out)["cases_sha256"] == pinned


@pytest.mark.parametrize(
    "contents,n,extras,message",
    [
        (b"clean-0\nconflict-0\nconflict-0\n", 1, (), "duplicate.*conflict-0"),
        (b"clean-0\nunknown\n", 1, (), "unknown"),
        (b"clean-0\nval-0\n", 1, (), "val-0.*train"),
        (b"clean-0\nconflict-0\n", 1, ("conflict-0",), "ambiguous.*conflict-0"),
        (b"clean-0\n\n", 1, (), "blank"),
        (b"clean-0\n", 2, (), "--n-cases"),
        (b"clean-0\n", 0, (), "--n-cases"),
        (b"clean-0\n", -1, (), "--n-cases"),
    ],
)
def test_frozen_list_validates_even_unselected_ids(tmp_path, mock_server, contents, n, extras, message):
    cp = small_cases(tmp_path, extra=[make_case(case_id, split="validation") for case_id in extras])
    out, case_ids = tmp_path / "r.jsonl", tmp_path / "ids.txt"
    case_ids.write_bytes(contents)
    with pytest.raises(ValueError, match=message):
        cr.run(cp, out, **run_kwargs(mock_server, n_cases=n, case_ids=case_ids, cases_sha256=cr.file_sha256(cp)))
    assert mock_server.requests == []
    assert not out.exists()


@pytest.mark.parametrize("change", ["bytes", "tail", "order", "add", "remove"])
def test_resume_refuses_frozen_list_drift(tmp_path, mock_server, change):
    cp, out = small_cases(tmp_path), tmp_path / "r.jsonl"
    case_ids = tmp_path / "ids.txt"
    case_ids.write_bytes(b"clean-0\nconflict-0\nmissing-0\n")
    kwargs = run_kwargs(mock_server, n_cases=1, cases_sha256=cr.file_sha256(cp))
    if change != "add":
        kwargs["case_ids"] = case_ids
    cr.run(cp, out, **kwargs)
    before = manifest_of(out)
    original_rows = out.read_bytes()
    request_count = len(mock_server.requests)
    assert cr.run(cp, out, **kwargs)["done_before"] == 1
    if change == "bytes":
        case_ids.write_bytes(b"clean-0\r\nconflict-0\r\nmissing-0\r\n")
    elif change == "tail":
        case_ids.write_bytes(b"clean-0\nmissing-0\n")
    elif change == "order":
        case_ids.write_bytes(b"conflict-0\nclean-0\nmissing-0\n")
    elif change == "add":
        kwargs["case_ids"] = case_ids
    else:
        kwargs.pop("case_ids")
    with pytest.raises(cr.ManifestMismatch, match="case_ids_sha256"):
        cr.run(cp, out, **kwargs)
    assert manifest_of(out) == before
    assert out.read_bytes() == original_rows
    assert len(mock_server.requests) == request_count


def test_manifest_binds_cases_prompts_and_settings(tmp_path, mock_server):
    cp, out = small_cases(tmp_path), tmp_path / "r.jsonl"
    cr.run(cp, out, **run_kwargs(mock_server, revision="ckpt-7", temperature=0.6, top_p=0.8, max_tokens=77))
    manifest = manifest_of(out)
    rows = read_jsonl(out)
    assert "case_ids_sha256" not in manifest
    assert manifest["case_ids"] == [r["case_id"] for r in rows]
    assert sorted(manifest["prompt_sha256"]) == sorted(manifest["case_ids"])
    assert all(len(v) == 64 for v in manifest["prompt_sha256"].values())
    assert (manifest["model"], manifest["revision"]) == ("mock-model", "ckpt-7")
    assert (manifest["seed"], manifest["n_cases"], manifest["group_size"]) == (0, 3, 2)
    assert (manifest["temperature"], manifest["top_p"], manifest["max_tokens"]) == (0.6, 0.8, 77)
    assert manifest["chat_template_kwargs"] == {"enable_thinking": False}
    assert manifest["tool_schema_sha256"] == cr._tool_schema_sha256()
    assert rows[0]["chat_template_kwargs"] == {"enable_thinking": False}


def test_resume_with_identical_settings_continues(tmp_path, mock_server):
    cp, out = small_cases(tmp_path), tmp_path / "r.jsonl"
    cr.run(cp, out, **run_kwargs(mock_server))
    before = out.read_text()
    n_req = len(mock_server.requests)
    res = cr.run(cp, out, **run_kwargs(mock_server))
    assert res["done_before"] == 3 and res["written"] == 0
    assert out.read_text() == before and len(mock_server.requests) == n_req


@pytest.mark.parametrize("change", [
    {"seed": 1},
    {"model": "other-model"},
    {"group_size": 3},
    {"revision": "ckpt-9"},
    {"temperature": 0.5},
    {"top_p": 0.5},
    {"max_tokens": 12},
    {"n_cases": 2},
])
def test_resume_with_different_settings_is_refused(tmp_path, mock_server, change):
    cp, out = small_cases(tmp_path), tmp_path / "r.jsonl"
    cr.run(cp, out, **run_kwargs(mock_server))
    before = out.read_text()
    with pytest.raises(cr.ManifestMismatch, match=", ".join(sorted(change))):
        cr.run(cp, out, **run_kwargs(mock_server, **change))
    assert out.read_text() == before


def test_resume_with_a_different_prompt_is_refused(tmp_path, mock_server):
    cp, out = small_cases(tmp_path), tmp_path / "r.jsonl"
    cr.run(cp, out, **run_kwargs(mock_server))
    rows = read_jsonl(cp)
    rows[0]["messages"][0]["content"] += "\n[extra] a clause added later"
    write_jsonl(cp, rows)
    with pytest.raises(cr.ManifestMismatch, match="prompt_sha256"):
        cr.run(cp, out, **run_kwargs(mock_server))


def test_output_without_a_manifest_is_refused(tmp_path, mock_server):
    cp, out = small_cases(tmp_path), tmp_path / "r.jsonl"
    out.write_text("")
    with pytest.raises(cr.ManifestMismatch):
        cr.run(cp, out, **run_kwargs(mock_server))
    assert mock_server.requests == []


# -------------------------------------------------------------------------- exit codes

def all_failing_cases(tmp_path):
    p = tmp_path / "cases.jsonl"
    write_jsonl(p, [make_case(f"{kind}-0", kind, extra_doc="FAIL_ME")
                    for kind in ("clean", "conflict", "missing_evidence")])
    return p


def test_cli_exits_nonzero_when_no_group_is_usable(tmp_path, mock_server):
    cp, out = all_failing_cases(tmp_path), tmp_path / "cli.jsonl"
    r = subprocess.run([sys.executable, "collect_rollouts.py", "--cases", str(cp), "--out", str(out),
                        "--base-url", mock_server.base_url, "--model", "m", "--revision", "r1", "--n-cases", "3", "--seed", "0",
                        "--group-size", "1"], cwd=RL_DIR, capture_output=True, text=True, timeout=120)
    assert r.returncode == 1, r.stderr
    assert json.loads(r.stdout) == {"selected": 3, "done_before": 0, "written": 0, "failed": 3}
    assert "no usable group" in r.stderr


def test_main_returns_one_without_usable_groups(tmp_path, monkeypatch, capsys):
    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def close(self):
            pass

    monkeypatch.setattr(cr.httpx, "Client", FakeClient)
    monkeypatch.setattr(cr, "run", lambda *a, **k: {"selected": 2, "done_before": 0, "written": 0, "failed": 2})
    code = cr.main(["--cases", str(tmp_path / "c.jsonl"), "--out", str(tmp_path / "o.jsonl"),
                    "--base-url", "http://h/v1", "--model", "m", "--revision", "r1", "--n-cases", "2", "--seed", "0"])
    captured = capsys.readouterr()
    assert code == 1
    assert json.loads(captured.out)["written"] == 0
    assert "no usable group" in captured.err


def test_cli_exits_two_on_manifest_mismatch(tmp_path, mock_server):
    cp, out = small_cases(tmp_path), tmp_path / "cli.jsonl"
    argv = [sys.executable, "collect_rollouts.py", "--cases", str(cp), "--out", str(out),
            "--base-url", mock_server.base_url, "--model", "m", "--revision", "r1", "--n-cases", "3", "--seed", "0",
            "--group-size", "2"]
    first = subprocess.run(argv, cwd=RL_DIR, capture_output=True, text=True, timeout=120)
    assert first.returncode == 0, first.stderr
    second = subprocess.run(argv[:-1] + ["1"], cwd=RL_DIR, capture_output=True, text=True, timeout=120)
    assert second.returncode == 2
    assert "group_size" in second.stderr and second.stdout == ""


# ------------------------------------------------------- review round 2 (M4, M5)


def test_revision_is_required(tmp_path, mock_server):
    cp = small_cases(tmp_path)
    with pytest.raises(ValueError, match="revision is required"):
        cr.run(cp, tmp_path / "r.jsonl", **run_kwargs(mock_server, revision=""))
    proc = subprocess.run(
        [sys.executable, "collect_rollouts.py", "--cases", str(cp), "--out", str(tmp_path / "o.jsonl"),
         "--base-url", mock_server.base_url, "--model", "m", "--n-cases", "1", "--seed", "0"],
        cwd=RL_DIR, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 2 and "--revision" in proc.stderr


def test_manifest_binds_revision_to_the_mounted_export(tmp_path, mock_server):
    export = tmp_path / "export"
    export.mkdir()
    (export / "config.json").write_text('{"a": 1}', encoding="utf-8")
    (export / "model-1.safetensors").write_bytes(b"x" * 10)
    cp, out = small_cases(tmp_path), tmp_path / "r.jsonl"
    cr.run(cp, out, **run_kwargs(mock_server, revision="ckpt-1", n_cases=1, model_dir=str(export)))
    manifest = json.loads(Path(f"{out}.manifest.json").read_text(encoding="utf-8"))
    assert manifest["revision"] == "ckpt-1" and manifest["export_digest"] == cr.export_digest(export)
    (export / "model-1.safetensors").write_bytes(b"x" * 11)  # another file mounted under the same revision string
    with pytest.raises(cr.ManifestMismatch, match="export_digest"):
        cr.run(cp, out, **run_kwargs(mock_server, revision="ckpt-1", n_cases=1, model_dir=str(export)))


def test_manifest_hashes_the_lookup_packet_including_its_date(tmp_path, mock_server):
    cp, out = small_cases(tmp_path), tmp_path / "r.jsonl"
    cr.run(cp, out, **run_kwargs(mock_server, n_cases=1))
    rows = [json.loads(line) for line in cp.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row["review_date"] = "2031-01-01"  # the tool answers with this date; the prompt text is unchanged
    write_jsonl(cp, rows)
    with pytest.raises(cr.ManifestMismatch, match="cases_sha256|packet_sha256"):
        cr.run(cp, out, **run_kwargs(mock_server, n_cases=1))


@pytest.mark.parametrize("frozen", [False, True])
def test_pinned_case_file_digest_is_enforced_and_recorded(tmp_path, mock_server, frozen):
    cp, out = small_cases(tmp_path), tmp_path / "r.jsonl"
    kwargs = run_kwargs(mock_server, n_cases=1)
    if frozen:
        case_ids = tmp_path / "ids.txt"
        case_ids.write_bytes(b"clean-0\n")
        kwargs["case_ids"] = case_ids
    with pytest.raises(ValueError, match="not the pinned"):
        cr.run(cp, out, **kwargs, cases_sha256="0" * 64)
    assert mock_server.requests == []
    cr.run(cp, out, **kwargs, cases_sha256=cr.file_sha256(cp))
    manifest = json.loads(Path(f"{out}.manifest.json").read_text(encoding="utf-8"))
    assert manifest["cases_sha256"] == cr.file_sha256(cp)


# ------------------------------------------------------------------ round 3 (H5): the export digest hashes every byte


def test_export_digest_changes_when_one_byte_of_a_large_shard_changes(tmp_path):
    export = tmp_path / "export"
    export.mkdir()
    (export / "tokenizer.json").write_text("{}", encoding="utf-8")
    shard = export / "model-00001-of-00001.safetensors"
    shard.write_bytes(b"\0" * (17 * 1024 * 1024))
    (export / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": shard.name}}), encoding="utf-8"
    )
    before = cr.export_digest(export)
    with shard.open("r+b") as handle:
        handle.seek(16 * 1024 * 1024 + 5)
        handle.write(b"\1")
    assert cr.export_digest(export) != before


def test_export_digest_refuses_an_index_naming_a_missing_shard(tmp_path):
    export = tmp_path / "export"
    export.mkdir()
    (export / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "model-00001-of-00002.safetensors"}}), encoding="utf-8"
    )
    with pytest.raises(FileNotFoundError, match="model-00001-of-00002"):
        cr.export_digest(export)


def test_check_export_compares_the_recorded_digest_with_the_directory(tmp_path):
    export = tmp_path / "export"
    export.mkdir()
    (export / "config.json").write_text("{}", encoding="utf-8")
    recorded = cr.export_digest(export)
    cr.check_export(recorded, export)
    (export / "config.json").write_text('{"a": 1}', encoding="utf-8")
    with pytest.raises(cr.ManifestMismatch, match="export"):
        cr.check_export(recorded, export)
    with pytest.raises(cr.ManifestMismatch, match="no export digest"):
        cr.check_export(None, export)
