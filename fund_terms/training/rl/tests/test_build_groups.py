import json
import math
import subprocess
import sys

import pytest

import build_groups as bg
import task_score as ts
from conftest import (RL_DIR, good_final, make_case, make_rollout, read_jsonl, wc_row,
                      wrong_overall_final, write_jsonl)
from lookup_tool import TOOL_SCHEMA

G = 4


def setup_world():
    """Four cases/rollouts: c-good (reward 1,1,0,0 shape), c-other, etc."""
    cases = [make_case("clean-0", "clean"), make_case("conflict-0", "conflict"), make_case("missing-0", "missing_evidence")]
    by = {c["id"]: c for c in cases}
    rollouts = [
        make_rollout(by["clean-0"], [good_final(by["clean-0"]), good_final(by["clean-0"]), wrong_overall_final(), "junk"], "clean"),
        make_rollout(by["conflict-0"], [good_final(by["conflict-0"])] * 4, "conflict"),
        make_rollout(by["missing-0"], [wrong_overall_final()] * 4, "missing_evidence"),
    ]
    return cases, rollouts


def wc_for(rollouts, fracs):
    return [wc_row(u, fracs[u["case_id"]]) for u in bg.to_unscored_rows(rollouts)]


FR = {"clean-0": [1, 2 / 3, 1, 0], "conflict-0": [1 / 3, 1, 2 / 3, 1], "missing-0": [1, 1, 1, 1]}


def test_to_unscored_rows():
    cases, rollouts = setup_world()
    rows = bg.to_unscored_rows(rollouts)
    assert [r["case_id"] for r in rows] == ["clean-0", "conflict-0", "missing-0"]
    r = rows[0]
    assert r["prompt"] == rollouts[0]["prompt"] and len(r["prompt"]) == 3
    assert r["completions"] == [[{"role": "assistant", "content": t}] for t in rollouts[0]["completions"]]
    assert r["tools"] == [TOOL_SCHEMA]


def test_merge_rewards_and_row_shape():
    cases, rollouts = setup_world()
    a, b, rep = bg.merge(rollouts, cases, wc_for(rollouts, FR), group_size=G)
    assert len(a) == len(b) == 3
    for row in a + b:
        assert set(row) == {"prompt", "completions", "rewards", "tools"}
        assert row["tools"] == [TOOL_SCHEMA]
    assert a[0]["prompt"] == rollouts[0]["prompt"] == b[0]["prompt"]
    assert a[0]["completions"] == b[0]["completions"] == bg.to_unscored_rows(rollouts)[0]["completions"]
    assert a[0]["rewards"] == [pytest.approx(x) for x in (1, 1, 0, 0)]
    assert b[0]["rewards"] == [pytest.approx(x) for x in (1, 2 / 3, 0, 0)]
    assert a[1]["rewards"] == [pytest.approx(1)] * 4
    assert b[1]["rewards"] == [pytest.approx(x) for x in FR["conflict-0"]]
    assert a[2]["rewards"] == [0] * 4 and b[2]["rewards"] == [0] * 4
    for ra, rb in zip(a, b):
        assert all(0 <= x <= 1 for x in ra["rewards"] + rb["rewards"])
        assert all(y <= x + 1e-12 for x, y in zip(ra["rewards"], rb["rewards"]))


def test_merge_reward_a_matches_task_score():
    cases, rollouts = setup_world()
    a, _, _ = bg.merge(rollouts, cases, wc_for(rollouts, FR), group_size=G)
    c = cases[0]
    expect = [ts.task_score(t, ts.case_gold(c), ts.case_prompt(c)) for t in rollouts[0]["completions"]]
    assert a[0]["rewards"] == [pytest.approx(x) for x in expect]


def test_merge_report_clean_run():
    cases, rollouts = setup_world()
    _, _, rep = bg.merge(rollouts, cases, wc_for(rollouts, FR), group_size=G)
    assert rep["rollout_groups"] == 3 and rep["kept"] == 3
    assert rep["dropped"] == {reason: 0 for reason in bg.DROP_REASONS}
    assert rep["group_size"] == G and rep["lengths"] is None
    assert rep["by_stratum"] == {"clean": 1, "conflict": 1, "missing_evidence": 1}
    # conflict-0 reward_A all 1, missing-0 reward_A all 0 -> equal in arm A; arm B: missing-0 all 0 equal, conflict varies
    assert rep["equal_reward_groups"] == {"arm_a": 2, "arm_b": 1}
    assert rep["unequal_reward_groups"] == {"arm_a": 1, "arm_b": 2}
    assert rep["mean_reward"]["arm_a"] == pytest.approx((2 + 4 + 0) / 12)
    assert rep["mean_reward"]["arm_b"] == pytest.approx((1 + 2 / 3 + (1 / 3 + 1 + 2 / 3 + 1)) / 12)


def test_dropped_groups_leave_both_arms():
    cases, rollouts = setup_world()
    wc = wc_for(rollouts, FR)
    wc = [r for r in wc if r["case_id"] != "clean-0"]            # missing_wc
    a, b, rep = bg.merge(rollouts, cases, wc, group_size=G)
    assert len(a) == len(b) == 2
    assert rep["kept"] == 2 and rep["dropped"]["missing_wc"] == 1
    assert all(r["prompt"] != rollouts[0]["prompt"] for r in a + b)


def test_incomplete_wc_dropped():
    cases, rollouts = setup_world()
    wc = wc_for(rollouts, FR)
    wc[1]["completions"] = wc[1]["completions"][:3]
    wc[1]["rewards"] = wc[1]["rewards"][:3]
    a, b, rep = bg.merge(rollouts, cases, wc, group_size=G)
    assert len(a) == len(b) == 2 and rep["dropped"]["incomplete_wc"] == 1


def test_wc_completion_mismatch_dropped_from_both():
    cases, rollouts = setup_world()
    wc = wc_for(rollouts, FR)
    wc[0]["completions"][0] = [{"role": "assistant", "content": "something else"}]
    a, b, rep = bg.merge(rollouts, cases, wc, group_size=G)
    assert len(a) == len(b) == 2 and rep["kept"] == 2


def test_wc_order_mismatch_dropped():
    cases, rollouts = setup_world()
    wc = wc_for(rollouts, FR)
    wc[0]["completions"] = list(reversed(wc[0]["completions"]))
    a, b, rep = bg.merge(rollouts, cases, wc, group_size=G)
    assert len(a) == len(b) == 2


def test_no_case_dropped():
    cases, rollouts = setup_world()
    a, b, rep = bg.merge(rollouts, cases[1:], wc_for(rollouts, FR), group_size=G)
    assert len(a) == len(b) == 2 and rep["dropped"]["no_case"] == 1


@pytest.mark.parametrize("bad", [1.5, -0.1, float("nan"), float("inf"), None])
def test_bad_reward_dropped(bad):
    cases, rollouts = setup_world()
    wc = wc_for(rollouts, FR)
    wc[2]["rewards"][1] = bad
    a, b, rep = bg.merge(rollouts, cases, wc, group_size=G)
    assert len(a) == len(b) == 2 and rep["dropped"]["bad_reward"] == 1
    for row in a + b:
        assert all(math.isfinite(x) for x in row["rewards"])


def test_short_rollout_dropped():
    cases, rollouts = setup_world()
    wc = wc_for(rollouts, FR)
    rollouts[1]["completions"] = rollouts[1]["completions"][:3]
    a, b, rep = bg.merge(rollouts, cases, wc, group_size=G)
    assert len(a) == len(b) == 2 and rep["dropped"]["short_rollout"] == 1


def test_report_counts_add_up():
    cases, rollouts = setup_world()
    wc = wc_for(rollouts, FR)[:2]
    wc[0]["rewards"][0] = 2.0
    _, _, rep = bg.merge(rollouts, cases, wc, group_size=G)
    assert rep["kept"] + sum(rep["dropped"].values()) == rep["rollout_groups"] == 3
    assert sum(rep["by_stratum"].values()) == rep["kept"]


def test_merge_empty_wc_keeps_nothing():
    cases, rollouts = setup_world()
    a, b, rep = bg.merge(rollouts, cases, [], group_size=G)
    assert a == [] and b == [] and rep["kept"] == 0 and rep["dropped"]["missing_wc"] == 3


def test_cli_fake_wc_deterministic(tmp_path):
    cases, rollouts = setup_world()
    r, u = tmp_path / "r.jsonl", tmp_path / "u.jsonl"
    write_jsonl(r, rollouts)
    run = lambda *a: subprocess.run([sys.executable, "build_groups.py", *a], cwd=RL_DIR, capture_output=True, text=True, timeout=120)
    assert run("prepare", "--rollouts", str(r), "--out", str(u)).returncode == 0
    assert read_jsonl(u) == bg.to_unscored_rows(rollouts)
    outs = []
    for name in ("w1.jsonl", "w2.jsonl"):
        p = run("fake-wc", "--in", str(u), "--out", str(tmp_path / name), "--seed", "7")
        assert p.returncode == 0, p.stderr
        outs.append(read_jsonl(tmp_path / name))
    assert outs[0] == outs[1] and len(outs[0]) == 3
    for row, src in zip(outs[0], read_jsonl(u)):
        assert row["case_id"] == src["case_id"] and row["completions"] == src["completions"]
        assert len(row["rewards"]) == G
        assert all(any(abs(x - v) < 1e-9 for v in (0, 1 / 3, 2 / 3, 1)) for x in row["rewards"])


def test_drop_equal_removes_only_groups_equal_in_both_arms():
    cases, rollouts = setup_world()
    a, b, rep = bg.merge(rollouts, cases, wc_for(rollouts, FR), group_size=G, drop_equal=True)
    # missing-0 is all 0 in both arms -> dropped; conflict-0 is all 1 in arm A but varies in arm B -> kept in both
    assert rep["kept"] == 2 and rep["dropped"]["equal_both"] == 1
    assert sum(rep["dropped"].values()) == 1
    assert [r["prompt"] for r in a] == [r["prompt"] for r in b]
    assert {r["prompt"][0]["content"] for r in a} == {r["prompt"][0]["content"] for r in rollouts[:2]}
    assert rep["equal_reward_groups"] == {"arm_a": 1, "arm_b": 0}
    assert rep["unequal_reward_groups"] == {"arm_a": 1, "arm_b": 2}
    assert rep["by_stratum"]["missing_evidence"] == 0


def test_drop_equal_is_off_by_default():
    cases, rollouts = setup_world()
    _, _, rep = bg.merge(rollouts, cases, wc_for(rollouts, FR), group_size=G)
    assert rep["kept"] == 3 and rep["dropped"]["equal_both"] == 0
