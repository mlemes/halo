# SPDX-License-Identifier: Apache-2.0
"""Focused tests for the CPU preflight gate: the G2 identity/share checks and the G3 advantage checks."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import preflight_gate as gate  # noqa: E402
import soft_reward as sr  # noqa: E402

PROMPT = """[CONTEXTO REGULATÓRIO]
[r-1] Um fundo deve cobrar taxa justa.
[r-2] O resgate ocorre em D+1.

[DOCUMENTO]
[c-1] O fundo paga o resgate em D+0.
[c-2] A taxa é de 90%.

Data de revisão: 2026-01-15"""

CONFLICT = {
    "type": "conflict",
    "clause_id": "c-1",
    "document_evidence_ids": ["c-1"],
    "provision_ids": ["r-2"],
    "edit": {"current_span": "O fundo paga o resgate em D+0.", "replacement_span": "O fundo paga o resgate em D+1."},
}
MISSING = {
    "type": "insufficient_information",
    "clause_id": "c-2",
    "document_evidence_ids": [],
    "provision_ids": ["r-1"],
    "question": "Qual é a taxa?",
}
GOOD = {
    "not_approvable": {"overall": "not_approvable", "findings": [CONFLICT]},
    "insufficient_information": {"overall": "insufficient_information", "findings": [MISSING]},
    "approvable": {"overall": "approvable", "findings": []},
}
WRONG = {
    "not_approvable": {"overall": "approvable", "findings": []},
    "insufficient_information": {"overall": "approvable", "findings": []},
    "approvable": {"overall": "not_approvable", "findings": [CONFLICT]},
}
RULE_CONFLICT, INTERNAL = sr.RULE_CONFLICT, sr.INTERNAL_CONTRADICTION


def raw(answer):
    return json.dumps(answer)


def flags(flagged=()):
    return {policy: policy in flagged for policy in sr.POLICIES}


def world():
    """10 not_approvable, 4 insufficient_information and 2 approvable groups of four answers each.

    The first correct answer of every not_approvable group is flagged, so arm B prefers the second one while arm A
    prefers the first: the arms diverge, and every correct answer still scores.
    """
    cases, rollouts, flag_rows = [], [], []
    spec = [("not_approvable", 10), ("insufficient_information", 4), ("approvable", 2)]
    for verdict, count in spec:
        for index in range(count):
            case_id = f"case-{verdict}-{index:02d}"
            case = {
                "id": case_id,
                "split": "train",
                "country": "BR",
                "version": "v1",
                "version_label": "v1",
                "source_sha256": f"source-{case_id}",
                "messages": [
                    {"role": "user", "content": PROMPT},
                    {"role": "assistant", "content": raw(GOOD[verdict])},
                ],
            }
            finals = [raw(GOOD[verdict]), raw(WRONG[verdict]), raw(GOOD[verdict]), raw(WRONG[verdict])]
            if verdict == "not_approvable":
                finals = [raw(GOOD[verdict]), raw(GOOD[verdict]), raw(WRONG[verdict]), raw(WRONG[verdict])]
                entries = [flags((RULE_CONFLICT, INTERNAL)), flags(), flags(), flags()]
            else:
                entries = [flags() for _ in finals]
            prompt = [{"role": "user", "content": PROMPT}]
            cases.append(case)
            rollouts.append({"case_id": case_id, "prompt": prompt,
                             "completions": [{"role": "assistant", "content": final} for final in finals]})
            flag_rows.append({"case_id": case_id, "prompt": prompt,
                              "completions": [{"role": "assistant", "content": final} for final in finals],
                              "flags": entries})
    return cases, rollouts, flag_rows


def selected_for(cases):
    return [case["id"] for case in cases]


def test_evaluate_passes_a_healthy_selection():
    cases, rollouts, flag_rows = world()
    result = gate.evaluate(rollouts, cases, flag_rows, selected_for(cases))
    assert result["passed"] is True
    assert {check["name"] for check in result["checks"]} == {
        "G2.selected_ids", "G2.verdict_shares", "G2.unequal_rewards",
        "G3a.no_negative_reward", "G3b.gate_and_zero", "G3c.verdict_advantages", "G3d.arm_divergence",
    }
    assert all(check["passed"] for check in result["checks"])


def test_a_missing_selected_id_fails_and_the_cli_exits_nonzero(tmp_path, capsys):
    cases, rollouts, flag_rows = world()
    rp = tmp_path / "rollouts.jsonl"
    cp = tmp_path / "cases.jsonl"
    fp = tmp_path / "flags.jsonl"
    sp = tmp_path / "selected.txt"
    for path, rows in ((rp, rollouts), (cp, cases), (fp, flag_rows)):
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    ids = selected_for(cases) + ["does-not-exist"]
    sp.write_text("".join(f"{case_id}\n" for case_id in ids), encoding="utf-8")
    out = tmp_path / "gate.json"
    assert gate.main(["--rollouts", str(rp), "--cases", str(cp), "--flags", str(fp),
                      "--selected", str(sp), "--out", str(out)]) == 1
    written = json.loads(out.read_text())
    assert written["passed"] is False
    failed = {check["name"] for check in written["checks"] if not check["passed"]}
    assert "G2.selected_ids" in failed


def test_an_all_equal_group_fails_g2():
    cases, rollouts, flag_rows = world()
    finals = [{"role": "assistant", "content": raw(GOOD["not_approvable"])}] * 4
    rollouts[0]["completions"] = flag_rows[0]["completions"] = finals
    result = gate.evaluate(rollouts, cases, flag_rows, selected_for(cases))
    checks = {check["name"]: check for check in result["checks"]}
    assert result["passed"] is False
    assert checks["G2.unequal_rewards"]["passed"] is False


def test_the_groups_dir_check_matches_the_recomputed_rewards(tmp_path):
    cases, rollouts, flag_rows = world()
    groups, issues = gate.recompute(rollouts, cases, flag_rows, selected_for(cases))
    assert not any(issues.values())
    for arm in ("a", "b"):
        rows = [
            {"prompt": row_prompt, "completions": row_completions, "rewards": group[f"rewards_{arm}"]}
            for row_prompt, row_completions, group in zip(
                (row["prompt"] for row in rollouts),
                (row["completions"] for row in rollouts),
                groups,
                strict=True,
            )
        ]
        (tmp_path / f"arm_{arm}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
        )
    result = gate.evaluate(rollouts, cases, flag_rows, selected_for(cases), groups_dir=tmp_path)
    checks = {check["name"]: check for check in result["checks"]}
    assert result["passed"] is True and checks["G2.groups_dir_rewards"]["passed"] is True

    (tmp_path / "arm_b.jsonl").write_text("", encoding="utf-8")
    result = gate.evaluate(rollouts, cases, flag_rows, selected_for(cases), groups_dir=tmp_path)
    assert result["passed"] is False


def test_z_norm_advantages_use_the_population_std():
    assert gate.z_norm_advantages([1.0, 1.0, 0.0, 0.0]) == pytest.approx([0.5 / 0.5001, 0.5 / 0.5001,
                                                                          -0.5 / 0.5001, -0.5 / 0.5001])
    assert gate.z_norm_advantages([1.0]) == [0.0]
