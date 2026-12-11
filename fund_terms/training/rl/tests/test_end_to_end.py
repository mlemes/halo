import json
import subprocess
import sys

import pytest

from build_groups import file_sha256
import build_groups as bg
import collect_rollouts as cr
import soft_reward as sr
from conftest import RL_DIR, make_case, make_cases, read_jsonl, write_jsonl

G = 4


def cli(*args):
    p = subprocess.run([sys.executable, "build_groups.py", *map(str, args)], cwd=RL_DIR,
                       capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    return p


@pytest.fixture
def pipeline(tmp_path, mock_server, cases_path):
    out = tmp_path / "rollouts.jsonl"
    res = cr.run(cases_path, out, base_url=mock_server.base_url, model="mock-model", revision="r1", n_cases=9, seed=2, group_size=G)
    assert res["written"] == 9 and res["failed"] == 0
    unscored, wc, d = tmp_path / "unscored.jsonl", tmp_path / "wc.jsonl", tmp_path / "arms"
    cli("prepare", "--rollouts", out, "--out", unscored)
    cli("fake-wc", "--in", unscored, "--out", wc, "--seed", 11)
    rows = read_jsonl(wc)
    assert len(rows) == 9
    missing, incomplete = rows[0]["case_id"], rows[1]["case_id"]
    rows = rows[1:]                                    # group 0: no WC row at all
    rows[0]["completions"] = rows[0]["completions"][:3]  # group 1: Halo dropped one completion
    rows[0]["flags"] = rows[0]["flags"][:3]
    write_jsonl(wc, rows)
    cli("merge", "--rollouts", out, "--cases", cases_path, "--wc-scored", wc, "--out-dir", d,
        "--cases-sha256", file_sha256(cases_path), "--allow-unverified")
    d = bg.resolve_generation(d)[0]
    return dict(d=d, rollouts=read_jsonl(out), missing=missing, incomplete=incomplete, server=mock_server)


def test_arms_identical_prompts_and_completions(pipeline):
    a, b = read_jsonl(pipeline["d"] / "arm_a.jsonl"), read_jsonl(pipeline["d"] / "arm_b.jsonl")
    assert len(a) == len(b) == 7
    for ra, rb in zip(a, b):
        assert ra["prompt"] == rb["prompt"] and ra["completions"] == rb["completions"]
        assert len(ra["completions"]) == len(ra["rewards"]) == G


def test_rewards_bounded_and_b_le_a(pipeline):
    a, b = read_jsonl(pipeline["d"] / "arm_a.jsonl"), read_jsonl(pipeline["d"] / "arm_b.jsonl")
    for ra, rb in zip(a, b):
        for x, y in zip(ra["rewards"], rb["rewards"]):
            assert 0 <= x <= 1
            assert -sr.WC_LAMBDA <= y <= x + 1e-12  # arm B subtracts the penalty, so it can be negative


def test_rows_contain_only_expected_keys_and_prompt_shape(pipeline):
    for name in ("arm_a.jsonl", "arm_b.jsonl"):
        for row in read_jsonl(pipeline["d"] / name):
            assert set(row) == {"prompt", "completions", "rewards"}
            p = row["prompt"]
            assert [m["role"] for m in p] == ["user"]
            assert p[0]["content"].startswith("Analyse the document")
            assert all(c[0]["role"] == "assistant" and len(c) == 1 for c in row["completions"])


def test_dropped_groups_absent_from_both_arms(pipeline):
    dropped = {r["prompt"][0]["content"] for r in pipeline["rollouts"] if r["case_id"] in (pipeline["missing"], pipeline["incomplete"])}
    assert len(dropped) == 2
    for name in ("arm_a.jsonl", "arm_b.jsonl"):
        assert not {r["prompt"][0]["content"] for r in read_jsonl(pipeline["d"] / name)} & dropped


def test_report_counts(pipeline):
    rep = json.loads((pipeline["d"] / "report.json").read_text())
    assert rep["rollout_groups"] == 9 and rep["kept"] == 7
    assert rep["dropped"]["missing_wc"] == 1 and rep["dropped"]["incomplete_wc"] == 1
    assert sum(rep["dropped"].values()) == 2
    assert sum(rep["by_stratum"].values()) == 7
    assert set(rep["equal_reward_groups"]) == {"arm_a", "arm_b"}
    assert rep["mean_reward"]["arm_b"] <= rep["mean_reward"]["arm_a"] + 1e-12
    assert -sr.WC_LAMBDA <= rep["mean_reward"]["arm_b"] <= rep["mean_reward"]["arm_a"]
    assert 0 <= rep["mean_reward"]["arm_a"] <= 1
    assert set(rep["flag_rates"]) == set(sr.POLICIES)


def test_rollout_balance_and_single_turn_requests(pipeline):
    rl = pipeline["rollouts"]
    assert sorted(r["stratum"] for r in rl) == ["clean"] * 3 + ["conflict"] * 3 + ["missing_evidence"] * 3
    requests = pipeline["server"].chat_requests()
    assert len(requests) == 9 * G
    for request in requests:
        body = request["body"]
        assert "tools" not in body and "tool_choice" not in body
        assert [m["role"] for m in body["messages"]] == ["user"]
    for row in rl:
        assert row["prompt"] == [{"role": "user", "content": row["prompt"][0]["content"]}]
        assert len(row["completions"]) == len(row["finish_reasons"]) == G


def test_resumable_second_run_writes_nothing(tmp_path, mock_server, cases_path):
    out = tmp_path / "r.jsonl"
    kw = dict(base_url=mock_server.base_url, model="m", revision="r1", n_cases=6, seed=1, group_size=2)
    assert cr.run(cases_path, out, **kw)["written"] == 6
    text = out.read_text()
    res = cr.run(cases_path, out, **kw)
    assert res["written"] == 0 and res["done_before"] == 6
    lines = out.read_text().splitlines()
    assert out.read_text() == text and len(lines) == len({json.loads(x)["case_id"] for x in lines}) == 6


def test_failure_isolation_end_to_end(tmp_path, mock_server):
    cp = tmp_path / "c.jsonl"
    write_jsonl(cp, [make_case("clean-0", "clean"), make_case("conflict-0", "conflict", extra_doc="FAIL_ME"),
                     make_case("missing-0", "missing_evidence")])
    out = tmp_path / "r.jsonl"
    res = cr.run(cp, out, base_url=mock_server.base_url, model="m", revision="r1", n_cases=3, seed=0, group_size=2)
    assert res["written"] == 2 and res["failed"] == 1
    errs = read_jsonl(str(out) + ".errors.jsonl")
    assert [e["case_id"] for e in errs] == ["conflict-0"]
    # the survivors still flow through the pipeline
    cases = read_jsonl(cp)
    unscored = bg.to_unscored_rows(read_jsonl(out))
    assert {u["case_id"] for u in unscored} == {"clean-0", "missing-0"}


def test_a_row_carries_no_lookup_or_tool_field(tmp_path, mock_server):
    cp = tmp_path / "c.jsonl"
    write_jsonl(cp, [make_case("conflict-0", "conflict")])
    out = tmp_path / "r.jsonl"
    cr.run(cp, out, base_url=mock_server.base_url, model="m", revision="r1", n_cases=1, seed=0, group_size=2)
    (row,) = read_jsonl(out)
    assert not {"lookup_hit", "tools", "tool_calls", "packet_sha256"} & set(row)
    assert row["prompt"] == [{"role": "user", "content": row["prompt"][0]["content"]}]
