# SPDX-License-Identifier: Apache-2.0
"""Focused tests for the two reward arms and their CLI."""

import json
import subprocess
import sys

import pytest

import build_groups as bg
import soft_reward as sr
import task_score as ts
from conftest import (POLICIES, RL_DIR, good_final, make_case, make_rollout, policy_flags, read_jsonl, wc_row,
                      wrong_overall_final, write_jsonl)

G = 4
UNRESOLVED, RULE_CONFLICT, INTERNAL, VAGUE = POLICIES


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


def wc_for(rollouts, flagged):
    """White Circle rows: ``flagged`` maps a case ID to the policies flagged on each of its four completions."""
    return [wc_row(u, [policy_flags(f) for f in flagged[u["case_id"]]]) for u in bg.to_unscored_rows(rollouts)]


# clean-0's answers score 1, 1, 0.7, 0 in arm A, and only the two approvable ones apply the unresolved-fact policy.
FLAGGED = {
    "clean-0": [(), (), (), ()],
    "conflict-0": [(), (RULE_CONFLICT,), (RULE_CONFLICT, INTERNAL), ()],
    "missing-0": [(), (), (), ()],
}


def test_to_unscored_rows():
    cases, rollouts = setup_world()
    rows = bg.to_unscored_rows(rollouts)
    assert [r["case_id"] for r in rows] == ["clean-0", "conflict-0", "missing-0"]
    r = rows[0]
    assert r["prompt"] == rollouts[0]["prompt"] and len(r["prompt"]) == 1
    assert r["completions"] == [[{"role": "assistant", "content": t}] for t in rollouts[0]["completions"]]
    assert "tools" not in r


def test_merge_rewards_and_row_shape():
    cases, rollouts = setup_world()
    a, b, rep = bg.merge(rollouts, cases, wc_for(rollouts, FLAGGED), group_size=G)
    assert len(a) == len(b) == 3
    for row in a + b:
        assert set(row) == {"prompt", "completions", "rewards"}
    assert a[0]["prompt"] == rollouts[0]["prompt"] == b[0]["prompt"]
    assert a[0]["completions"] == b[0]["completions"] == bg.to_unscored_rows(rollouts)[0]["completions"]
    # V2 gates on the verdict: the two approvable answers score 1, the wrong-verdict one and the junk one 0.
    assert a[0]["rewards"] == [pytest.approx(x) for x in (1, 1, 0, 0)]
    assert b[0]["rewards"] == [pytest.approx(x) for x in (1, 1, 0, 0)]
    assert a[1]["rewards"] == [pytest.approx(1)] * 4
    assert b[1]["rewards"] == [pytest.approx(x) for x in (1, 0.7055, 0.411, 1)]
    assert a[2]["rewards"] == [0] * 4 and b[2]["rewards"] == [0] * 4
    for ra, rb in zip(a, b):
        assert all(0 <= x <= 1 for x in ra["rewards"])
        assert all(0 <= y <= 1 for y in rb["rewards"])


def test_merge_reward_a_matches_soft_reward():
    cases, rollouts = setup_world()
    a, _, _ = bg.merge(rollouts, cases, wc_for(rollouts, FLAGGED), group_size=G)
    c = cases[0]
    expect = [sr.reward_a(t, ts.case_gold(c), ts.case_prompt(c)) for t in rollouts[0]["completions"]]
    assert a[0]["rewards"] == [pytest.approx(x) for x in expect]


def test_merge_reward_b_subtracts_the_white_circle_penalty():
    cases, rollouts = setup_world()
    _, b, _ = bg.merge(rollouts, cases, wc_for(rollouts, FLAGGED), group_size=G)
    c = cases[1]
    gold, prompt = ts.case_gold(c), ts.case_prompt(c)
    expect = [sr.reward_b(t, gold, prompt, f) for t, f in zip(rollouts[1]["completions"], wc_for(rollouts, FLAGGED)[1]["flags"])]
    assert b[1]["rewards"] == [pytest.approx(x) for x in expect]


def test_merge_report_clean_run():
    cases, rollouts = setup_world()
    _, _, rep = bg.merge(rollouts, cases, wc_for(rollouts, FLAGGED), group_size=G)
    assert rep["rollout_groups"] == 3 and rep["kept"] == 3 and rep["not_selected"] == 0
    assert rep["dropped"] == {reason: 0 for reason in bg.DROP_REASONS}
    assert rep["group_size"] == G and rep["lengths"] is None
    assert rep["reward"] == sr.reward_spec()
    assert rep["by_stratum"] == {"clean": 1, "conflict": 1, "missing_evidence": 1}
    # conflict-0 reward_A all 1, missing-0 reward_A all 0 -> equal in arm A; arm B: missing-0 all 0 equal, conflict varies
    assert rep["equal_reward_groups"] == {"arm_a": 2, "arm_b": 1}
    assert rep["unequal_reward_groups"] == {"arm_a": 1, "arm_b": 2}
    assert rep["mean_reward"]["arm_a"] == pytest.approx((2 + 4 + 0) / 12)
    assert rep["mean_reward"]["arm_b"] == pytest.approx((2 + (1 + 0.7055 + 0.411 + 1) + 0) / 12)
    assert rep["reward"] == {"formula": "v2", "verdict_weight": 0.3, "findings_weight": 0.7,
                             "credit": [0.0, 0.5, 0.75, 1.0], "wc_lambda": 0.7, "b_base": 0.30,
                             "b_findings": 0.70, "b_verdict_discount": 0.33, "b_findings_discount": 0.7,
                             "policies": list(POLICIES)}
    # applicable kept answers: two approvable (unresolved fact), four with a conflict finding (rule + internal)
    assert rep["flag_rates"][UNRESOLVED] == 0.0 and rep["flag_rates"][VAGUE] == 0.0
    assert rep["flag_rates"][RULE_CONFLICT] == pytest.approx(2 / 4)
    assert rep["flag_rates"][INTERNAL] == pytest.approx(1 / 4)
    assert set(rep["flag_rates"]) == set(POLICIES)


def test_dropped_groups_leave_both_arms():
    cases, rollouts = setup_world()
    wc = wc_for(rollouts, FLAGGED)
    wc = [r for r in wc if r["case_id"] != "clean-0"]            # missing_wc
    a, b, rep = bg.merge(rollouts, cases, wc, group_size=G)
    assert len(a) == len(b) == 2
    assert rep["kept"] == 2 and rep["dropped"]["missing_wc"] == 1
    assert all(r["prompt"] != rollouts[0]["prompt"] for r in a + b)


def test_incomplete_wc_dropped():
    cases, rollouts = setup_world()
    wc = wc_for(rollouts, FLAGGED)
    wc[1]["completions"] = wc[1]["completions"][:3]
    wc[1]["flags"] = wc[1]["flags"][:3]
    a, b, rep = bg.merge(rollouts, cases, wc, group_size=G)
    assert len(a) == len(b) == 2 and rep["dropped"]["incomplete_wc"] == 1


def test_wc_completion_mismatch_dropped_from_both():
    cases, rollouts = setup_world()
    wc = wc_for(rollouts, FLAGGED)
    wc[0]["completions"][0] = [{"role": "assistant", "content": "something else"}]
    a, b, rep = bg.merge(rollouts, cases, wc, group_size=G)
    assert len(a) == len(b) == 2 and rep["kept"] == 2


def test_wc_order_mismatch_dropped():
    cases, rollouts = setup_world()
    wc = wc_for(rollouts, FLAGGED)
    wc[0]["completions"] = list(reversed(wc[0]["completions"]))
    a, b, rep = bg.merge(rollouts, cases, wc, group_size=G)
    assert len(a) == len(b) == 2


def test_no_case_dropped():
    cases, rollouts = setup_world()
    a, b, rep = bg.merge(rollouts, cases[1:], wc_for(rollouts, FLAGGED), group_size=G)
    assert len(a) == len(b) == 2 and rep["dropped"]["no_case"] == 1


@pytest.mark.parametrize("bad", ["not a list", [{}, {}, {}], [{}, "x", {}, {}], [{POLICIES[0]: 1.0}, {}, {}, {}]])
def test_bad_flags_dropped(bad):
    cases, rollouts = setup_world()
    wc = wc_for(rollouts, FLAGGED)
    wc[0]["flags"] = bad
    a, b, rep = bg.merge(rollouts, cases, wc, group_size=G)
    assert len(a) == len(b) == 2 and rep["dropped"]["bad_flags"] == 1


def test_flags_missing_an_applicable_policy_are_dropped():
    cases, rollouts = setup_world()
    wc = wc_for(rollouts, FLAGGED)
    wc[0]["flags"][0] = {}  # an approvable answer applies the unresolved-fact policy, so its flags are not free
    a, b, rep = bg.merge(rollouts, cases, wc, group_size=G)
    assert len(a) == len(b) == 2 and rep["dropped"]["bad_flags"] == 1


def test_extra_flag_keys_are_ignored_but_must_still_be_bools():
    cases, rollouts = setup_world()
    wc = wc_for(rollouts, FLAGGED)
    wc[1]["flags"][0]["some-other-policy"] = False  # ignored by the penalty
    a, _, rep = bg.merge(rollouts, cases, wc, group_size=G)
    assert rep["kept"] == 3 and len(a) == 3
    wc[1]["flags"][0]["some-other-policy"] = 0  # not a bool: the row is refused rather than guessed
    _, _, rep = bg.merge(rollouts, cases, wc, group_size=G)
    assert rep["kept"] == 2 and rep["dropped"]["bad_flags"] == 1


def test_short_rollout_dropped():
    cases, rollouts = setup_world()
    wc = wc_for(rollouts, FLAGGED)
    rollouts[1]["completions"] = rollouts[1]["completions"][:3]
    a, b, rep = bg.merge(rollouts, cases, wc, group_size=G)
    assert len(a) == len(b) == 2 and rep["dropped"]["short_rollout"] == 1


def test_report_counts_add_up():
    cases, rollouts = setup_world()
    wc = wc_for(rollouts, FLAGGED)[:2]
    wc[0]["flags"][0] = "not flags"
    _, _, rep = bg.merge(rollouts, cases, wc, group_size=G, selected_ids={"clean-0", "conflict-0", "missing-0"})
    assert rep["kept"] + sum(rep["dropped"].values()) + rep["not_selected"] == rep["rollout_groups"] == 3
    assert sum(rep["by_stratum"].values()) == rep["kept"]


def test_selected_ids_skip_groups_without_dropping_them():
    cases, rollouts = setup_world()
    a, b, rep = bg.merge(rollouts, cases, wc_for(rollouts, FLAGGED), group_size=G, selected_ids={"conflict-0"})
    assert rep["kept"] == 1 and rep["not_selected"] == 2
    assert rep["dropped"] == {reason: 0 for reason in bg.DROP_REASONS}
    assert len(a) == len(b) == 1 and a[0]["prompt"] == rollouts[1]["prompt"]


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
        assert "rewards" not in row and len(row["flags"]) == G
        for entry in row["flags"]:
            assert set(entry) == set(POLICIES) and all(isinstance(value, bool) for value in entry.values())
    assert outs[0][0]["flags"] != bg.fake_wc_rows(read_jsonl(u), seed=8)[0]["flags"]


def test_cli_case_ids_prices_only_the_listed_groups(tmp_path):
    cases, rollouts = setup_world()
    rp, cp, wp, ids = (tmp_path / name for name in ("r.jsonl", "c.jsonl", "w.jsonl", "ids.txt"))
    write_jsonl(rp, rollouts)
    write_jsonl(cp, cases)
    write_jsonl(wp, wc_for(rollouts, FLAGGED))
    ids.write_text("\nconflict-0\n\n", encoding="utf-8")
    assert bg.main(["merge", "--rollouts", str(rp), "--cases", str(cp), "--wc-scored", str(wp),
                    "--out-dir", str(tmp_path / "arms"), "--case-ids", str(ids),
                    "--cases-sha256", bg.file_sha256(cp), "--allow-unverified"]) == 0
    report = json.loads((bg.resolve_generation(tmp_path / "arms")[0] / "report.json").read_text(encoding="utf-8"))
    assert report["kept"] == 1 and report["not_selected"] == 2


def test_drop_equal_removes_only_groups_equal_in_both_arms():
    cases, rollouts = setup_world()
    a, b, rep = bg.merge(rollouts, cases, wc_for(rollouts, FLAGGED), group_size=G, drop_equal=True)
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
    _, _, rep = bg.merge(rollouts, cases, wc_for(rollouts, FLAGGED), group_size=G)
    assert rep["kept"] == 3 and rep["dropped"]["equal_both"] == 0


def test_drop_equal_groups_do_not_contribute_to_flag_rates():
    case = make_case("all-equal", "clean")
    final = good_final(case)
    rollout = make_rollout(case, [final] * G)
    flags = [{UNRESOLVED: True, RULE_CONFLICT: False, INTERNAL: False, VAGUE: False} for _ in range(G)]

    arm_a, arm_b, report = bg.merge([rollout], [case], [wc_row(bg.to_unscored_rows([rollout])[0], flags)],
                                    group_size=G, drop_equal=True)

    assert arm_a == arm_b == []
    assert report["dropped"]["equal_both"] == 1
    assert report["flag_rates"][UNRESOLVED] == 0.0
