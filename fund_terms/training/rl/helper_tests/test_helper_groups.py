# SPDX-License-Identifier: Apache-2.0
"""Focused tests for the two reward arms and their CLI."""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import build_groups  # noqa: E402

PROMPT = """[CONTEXTO REGULATÓRIO]
# Ruleset t@2026-01-01

[redação aplicável à data de revisão | versão: v1]

[r-1] Um fundo deve cobrar taxa justa.
[r-2] O resgate ocorre em D+1.

[DOCUMENTO]
[c-1] O fundo paga o resgate em D+0.

Data de revisão: 2026-01-15"""

CONFLICT = {
    "type": "conflict",
    "provision_ids": ["r-2"],
    "edit": {"current_span": "O fundo paga o resgate em D+0.", "replacement_span": "O fundo paga o resgate em D+1."},
}
MISSING = {"type": "insufficient_information", "provision_ids": ["r-1"], "question": "Qual é a taxa?"}


def prompt_for(case_id):
    """The case prompt, with the case id in it so two cases never share a transcript."""
    return f"{PROMPT}\n\n[c-9] Cláusula do caso {case_id}."


def make_case(case_id, findings, overall):
    gold = {"overall": overall, "findings": findings}
    return {
        "id": case_id,
        "split": "train",
        "messages": [{"role": "user", "content": prompt_for(case_id)},
                     {"role": "assistant", "content": json.dumps(gold)}],
    }


def raw(findings, overall):
    return json.dumps({"overall": overall, "findings": findings})


CASES = [
    make_case("c-clean", [], "approvable"),
    make_case("c-conflict", [CONFLICT], "not_approvable"),
]


def history(case_id="c-clean"):
    """The one user message a rollout carries: the case prompt, as the SFT run and the eval send it."""
    return [{"role": "user", "content": prompt_for(case_id)}]


def rollout(case_id, finals):
    return {"case_id": case_id, "stratum": "clean", "prompt": history(case_id), "completions": finals,
            "finish_reasons": ["stop"] * len(finals), "model": "m"}


POLICIES = build_groups.WC_POLICIES
UNRESOLVED, RULE_CONFLICT, INTERNAL, VAGUE = POLICIES


def flags(flagged=()):
    """One completion's White Circle flags: every policy clear except the ones in ``flagged``."""
    return {policy: policy in flagged for policy in POLICIES}


def wc_row(case_id, finals, row_flags):
    return {"case_id": case_id, "prompt": history(case_id),
            "completions": [[{"role": "assistant", "content": text}] for text in finals], "flags": row_flags}


def test_prepare_wraps_completions():
    rows = build_groups.to_unscored_rows([rollout("c-clean", ["a", "b"])])
    assert rows == [{"case_id": "c-clean", "prompt": history("c-clean"),
                     "completions": [[{"role": "assistant", "content": "a"}], [{"role": "assistant", "content": "b"}]]}]


def test_merge_prices_both_arms():
    clean = [raw([], "approvable")] * 4
    conflict = [raw([MISSING], "approvable")] * 4  # wrong verdict, no finding match: arm A is 0
    rollouts = [rollout("c-clean", clean), rollout("c-conflict", conflict)]
    wc = [wc_row("c-clean", clean, [flags(), flags((UNRESOLVED,)), flags(), flags()]),
          wc_row("c-conflict", conflict, [flags((UNRESOLVED,)), flags(), flags((UNRESOLVED, VAGUE)), flags()])]
    arm_a, arm_b, report = build_groups.merge(rollouts, CASES, wc)

    assert [set(row) for row in arm_a] == [{"prompt", "completions", "rewards"}] * 2
    assert [set(row) for row in arm_b] == [{"prompt", "completions", "rewards"}] * 2
    assert arm_a[0]["completions"] == [[{"role": "assistant", "content": raw([], "approvable")}]] * 4
    assert arm_a[0]["rewards"] == [1.0] * 4
    # the approvable answer applies the unresolved-fact policy; flagging it gives w=1 -> 0.30 * 0.67 + 0.70 * 0.3
    assert [round(value, 6) for value in arm_b[0]["rewards"]] == [1.0, 0.411, 1.0, 1.0]
    assert arm_a[1]["rewards"] == [0.0] * 4  # the wrong verdict is worth nothing
    assert arm_b[1]["rewards"] == [0.0] * 4  # arm B is gated the same way, so it is never negative
    assert all(0 <= y <= 1 for row in arm_b for y in row["rewards"])
    assert report["rollout_groups"] == 2 and report["kept"] == 2
    assert report["dropped"] == {reason: 0 for reason in build_groups.DROP_REASONS}
    assert report["group_size"] == 4 and report["lengths"] is None
    assert report["by_stratum"] == {"clean": 1, "conflict": 1, "missing_evidence": 0}
    assert report["equal_reward_groups"] == {"arm_a": 2, "arm_b": 1}
    assert report["unequal_reward_groups"] == {"arm_a": 0, "arm_b": 1}
    assert report["mean_reward"]["arm_a"] == 0.5
    assert math.isclose(report["mean_reward"]["arm_b"], (1.0 + 0.411 + 1.0 + 1.0) / 8)
    assert set(report["flag_rates"]) == set(POLICIES)


def test_each_drop_reason():
    good = [raw([], "approvable")] * 4
    cases = CASES + [make_case(f"x-{name}", [], "approvable") for name in ("missing", "incomplete", "short")]
    rollouts = [
        rollout("c-clean", good),
        rollout("x-missing", good),  # no wc row
        rollout("x-incomplete", good),  # wc row with 3 completions
        rollout("x-absent", good),  # no case
        rollout("x-short", good[:3]),  # 3 completions in the rollout
    ]
    wc = [
        wc_row("c-clean", good, [flags() for _ in good]),
        wc_row("x-incomplete", good[:3], [flags() for _ in good[:3]]),
        wc_row("x-absent", good, [flags() for _ in good]),
        wc_row("x-short", good[:3], [flags() for _ in good[:3]]),
    ]
    arm_a, arm_b, report = build_groups.merge(rollouts, cases, wc)
    assert report["kept"] == 1 and len(arm_a) == len(arm_b) == 1
    assert report["dropped"] == {reason: 0 for reason in build_groups.DROP_REASONS} | {
        "short_rollout": 1, "missing_wc": 1, "incomplete_wc": 1, "no_case": 1,
    }


def test_bad_flags_are_dropped():
    good = [raw([], "approvable")] * 4  # every answer applies the unresolved-fact policy
    bad = [
        "not a list",
        [flags()] * 3,
        [flags(), "x", flags(), flags()],
        [{UNRESOLVED: 1}] + [flags()] * 3,
        [{}] + [flags()] * 3,  # an applicable policy is missing, so the row is not priced
    ]
    for row_flags in bad:
        arm_a, _, report = build_groups.merge([rollout("c-clean", good)], CASES, [wc_row("c-clean", good, row_flags)])
        assert report["kept"] == 0 and arm_a == []
        assert report["dropped"]["bad_flags"] == 1
        assert report["mean_reward"] == {"arm_a": 0.0, "arm_b": 0.0}
        assert report["by_stratum"] == {"clean": 0, "conflict": 0, "missing_evidence": 0}


def test_merge_accepts_paths_and_missing_cases(tmp_path):
    rollouts = [rollout("c-clean", [raw([], "approvable")] * 4)]
    wc = [wc_row("c-clean", rollouts[0]["completions"], [flags() for _ in range(4)])]
    rp, cp, wp = tmp_path / "r.jsonl", tmp_path / "c.jsonl", tmp_path / "w.jsonl"
    for path, rows in ((rp, rollouts), (cp, CASES), (wp, wc)):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    _, _, report = build_groups.merge(rp, cp, wp)
    assert report["kept"] == 1


def test_fake_wc_is_deterministic_and_flagged(tmp_path):
    rows = build_groups.to_unscored_rows([rollout("c-clean", ["a", "b", "c", "d"])])
    first = build_groups.fake_wc_rows(rows, seed=5)
    assert first == build_groups.fake_wc_rows(rows, seed=5)
    assert len(first[0]["flags"]) == 4 and "rewards" not in first[0]
    for entry in first[0]["flags"]:
        assert set(entry) == set(POLICIES) and all(isinstance(value, bool) for value in entry.values())
    assert first[0]["flags"] != build_groups.fake_wc_rows(rows, seed=6)[0]["flags"]


def test_cli_round_trip(tmp_path, capsys):
    rollouts = [rollout("c-clean", [raw([], "approvable")] * 4)]
    rp = tmp_path / "rollouts.jsonl"
    rp.write_text("".join(json.dumps(row) + "\n" for row in rollouts), encoding="utf-8")
    cp = tmp_path / "cases.jsonl"
    cp.write_text("".join(json.dumps(row) + "\n" for row in CASES), encoding="utf-8")
    unscored, scored = tmp_path / "unscored.jsonl", tmp_path / "scored.jsonl"
    out_dir = tmp_path / "groups"

    assert build_groups.main(["prepare", "--rollouts", str(rp), "--out", str(unscored)]) == 0
    assert build_groups.main(["fake-wc", "--in", str(unscored), "--out", str(scored), "--seed", "2"]) == 0
    assert build_groups.main(["merge", "--rollouts", str(rp), "--cases", str(cp),
                              "--wc-scored", str(scored), "--out-dir", str(out_dir),
                              "--cases-sha256", build_groups.file_sha256(cp), "--allow-unverified"]) == 0
    out_dir, _ = build_groups.resolve_generation(out_dir)
    report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert report["kept"] == 1
    for name in ("arm_a.jsonl", "arm_b.jsonl"):
        rows = [json.loads(line) for line in (out_dir / name).read_text(encoding="utf-8").splitlines() if line]
        assert len(rows) == 1 and set(rows[0]) == {"prompt", "completions", "rewards"}
    assert capsys.readouterr().out.strip().startswith("{")
