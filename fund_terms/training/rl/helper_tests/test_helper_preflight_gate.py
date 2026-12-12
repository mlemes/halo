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


def world(countries=("BR", "US")):
    """10 not_approvable, 4 insufficient_information and 2 approvable groups of four answers each, per country.

    The first correct answer of every not_approvable group is flagged, so arm B prefers the second one while arm A
    prefers the first: the arms diverge, and every correct answer still scores.
    """
    cases, rollouts, flag_rows = [], [], []
    spec = [("not_approvable", 10), ("insufficient_information", 4), ("approvable", 2)]
    for country in countries:
        for verdict, count in spec:
            for index in range(count):
                case_id = f"{country}-{verdict}-{index:02d}"
                case = {
                    "id": case_id,
                    "split": "train",
                    "country": country,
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
        "G2.selected_ids", "G2.verdict_shares", "G2.countries", "G2.unequal_rewards",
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


def test_z_norm_advantages_use_the_sample_std_like_halo():
    """Halo's ``_z_norm`` divides by ``np.std(rewards, ddof=1)``; the population std would inflate every gap by
    ``sqrt(4/3) = 1.1547`` at a group of four."""
    std = (4 * 0.5 ** 2 / 3) ** 0.5  # sample std of [1, 1, 0, 0]
    assert gate.z_norm_advantages([1.0, 1.0, 0.0, 0.0]) == pytest.approx(
        [0.5 / (std + 1e-4), 0.5 / (std + 1e-4), -0.5 / (std + 1e-4), -0.5 / (std + 1e-4)]
    )
    population = 0.5 / (0.5 + 1e-4)
    assert gate.z_norm_advantages([1.0, 1.0, 0.0, 0.0])[0] < population / 1.15
    assert gate.z_norm_advantages([1.0]) == [0.0]  # n = 1: std 1.0, as Halo's else branch


def test_a_selection_without_both_countries_fails_g2():
    cases, rollouts, flag_rows = world(countries=("BR",))
    result = gate.evaluate(rollouts, cases, flag_rows, selected_for(cases))
    checks = {check["name"]: check for check in result["checks"]}
    assert result["passed"] is False and checks["G2.countries"]["passed"] is False


def test_a_non_train_case_a_prompt_mismatch_and_bad_flags_fail_the_identity_check():
    cases, rollouts, flag_rows = world()
    cases[0]["split"] = "validation"
    result = gate.evaluate(rollouts, cases, flag_rows, selected_for(cases))
    assert result["checks"][0]["value"]["not_train"] == [cases[0]["id"]]

    cases, rollouts, flag_rows = world()
    rollouts[0]["prompt"] = [{"role": "user", "content": PROMPT + " edited"}]
    flag_rows[0]["prompt"] = rollouts[0]["prompt"]
    result = gate.evaluate(rollouts, cases, flag_rows, selected_for(cases))
    assert result["checks"][0]["value"]["prompt_mismatch"] == [cases[0]["id"]]

    cases, rollouts, flag_rows = world()
    # every insufficient_information answer applies the vague-question policy; a dict without it is what merge
    # drops as bad_flags. (The fixture's insufficient groups share one transcript hash, so all of them change.)
    bad = {case["id"] for case in cases if "-insufficient_information-" in case["id"]}
    for row in flag_rows:
        if row["case_id"] in bad:
            row["flags"] = [{}] * 4
    result = gate.evaluate(rollouts, cases, flag_rows, selected_for(cases))
    assert set(result["checks"][0]["value"]["bad_flags"]) == bad


def test_two_selected_cases_with_one_source_fail_the_identity_check():
    cases, rollouts, flag_rows = world()
    cases[1]["source_sha256"] = cases[0]["source_sha256"]
    result = gate.evaluate(rollouts, cases, flag_rows, selected_for(cases))
    assert result["checks"][0]["value"]["duplicate_sources"] == [cases[0]["source_sha256"]]


def _write_generation_dir(parent, rollouts, groups, report):
    """Write a content-addressed generation directory named by ``build_groups._generation_id``."""
    import build_groups as bg

    staging = parent / "_staging"
    staging.mkdir(parents=True, exist_ok=True)
    _flat_arms(staging, rollouts, groups)
    gen_id = bg._generation_id(staging / "arm_a.jsonl", staging / "arm_b.jsonl", report)
    full_report = {**report, "generation": gen_id}
    (staging / "report.json").write_text(json.dumps(full_report), encoding="utf-8")
    target = parent / gen_id
    staging.rename(target)
    return target


def test_a_flat_groups_dir_reports_verified_but_gates_on_the_reward_spec(tmp_path):
    cases, rollouts, flag_rows = world()
    groups, issues = gate.recompute(rollouts, cases, flag_rows, selected_for(cases))
    assert not any(issues.values())
    stale = dict(sr.reward_spec(), formula="v1")
    stale_dir = _write_generation_dir(tmp_path / "stale", rollouts, groups, {"verified": True, "reward": stale})
    result = gate.evaluate(rollouts, cases, flag_rows, selected_for(cases), groups_dir=stale_dir)
    checks = {check["name"]: check for check in result["checks"]}
    assert result["passed"] is False and checks["G2.groups_dir_rewards"]["passed"] is False
    # Not yet verified: reported, not gating (the train path refuses an unverified generation itself).
    unverified_dir = _write_generation_dir(
        tmp_path / "unverified", rollouts, groups, {"verified": False, "reward": sr.reward_spec()}
    )
    result = gate.evaluate(rollouts, cases, flag_rows, selected_for(cases), groups_dir=unverified_dir)
    checks = {check["name"]: check for check in result["checks"]}
    assert result["passed"] is True and checks["G2.groups_dir_rewards"]["value"]["verified"] is False


def _flat_arms(tmp_path, rollouts, groups):
    """The two arm files of a generation, written flat (the local smoke's layout)."""
    for arm in ("a", "b"):
        rows = [{"prompt": row["prompt"], "completions": row["completions"], "rewards": group[f"rewards_{arm}"]}
                for row, group in zip(rollouts, groups, strict=True)]
        (tmp_path / f"arm_{arm}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
        )


def test_a_groups_root_goes_through_build_groups_resolve_generation(tmp_path, monkeypatch):
    cases, rollouts, flag_rows = world()
    groups, issues = gate.recompute(rollouts, cases, flag_rows, selected_for(cases))
    assert not any(issues.values())
    generation = tmp_path / "generation"
    generation.mkdir()
    _flat_arms(generation, rollouts, groups)
    (generation / "report.json").write_text(
        json.dumps({"verified": True, "reward": sr.reward_spec()}), encoding="utf-8"
    )
    roots = []

    def resolve(root):
        roots.append(root)
        return generation, "generation"

    monkeypatch.setattr(gate, "resolve_generation", resolve)
    result = gate.evaluate(rollouts, cases, flag_rows, selected_for(cases), groups_dir=tmp_path)
    assert result["passed"] is True and roots == [tmp_path]
    (generation / "report.json").write_text(
        json.dumps({"verified": True, "reward": dict(sr.reward_spec(), formula="v1")}), encoding="utf-8"
    )
    result = gate.evaluate(rollouts, cases, flag_rows, selected_for(cases), groups_dir=tmp_path)
    assert result["passed"] is False


def test_a_flat_generation_is_not_resolved(tmp_path, monkeypatch):
    cases, rollouts, flag_rows = world()
    groups, _issues = gate.recompute(rollouts, cases, flag_rows, selected_for(cases))
    _flat_arms(tmp_path, rollouts, groups)

    def forbidden(root):
        raise AssertionError("a flat directory holding arm_a.jsonl with no report.json is read flat")

    monkeypatch.setattr(gate, "resolve_generation", forbidden)
    assert gate.evaluate(rollouts, cases, flag_rows, selected_for(cases), groups_dir=tmp_path)["passed"] is True


def test_groups_dir_with_report_json_calls_resolve_generation_and_refuses_tampering_or_rename(tmp_path):
    """B4: whenever report.json exists in groups_dir, _groups_dir_check must call resolve_generation."""
    cases, rollouts, flag_rows = world()
    groups, issues = gate.recompute(rollouts, cases, flag_rows, selected_for(cases))
    assert not any(issues.values())
    gen_dir = _write_generation_dir(
        tmp_path / "valid", rollouts, groups, {"verified": True, "reward": sr.reward_spec()}
    )
    assert gate.evaluate(rollouts, cases, flag_rows, selected_for(cases), groups_dir=gen_dir)["passed"] is True

    # Renaming the directory breaks _check_content
    renamed = tmp_path / "renamed-dir"
    gen_dir.rename(renamed)
    result = gate.evaluate(rollouts, cases, flag_rows, selected_for(cases), groups_dir=renamed)
    checks = {check["name"]: check for check in result["checks"]}
    assert result["passed"] is False and checks["G2.groups_dir_rewards"]["passed"] is False

    # Tampering with report.json inside a properly named dir breaks _check_content
    gen_dir2 = _write_generation_dir(
        tmp_path / "tamper", rollouts, groups, {"verified": True, "reward": sr.reward_spec()}
    )
    rep = json.loads((gen_dir2 / "report.json").read_text(encoding="utf-8"))
    rep["extra_tamper"] = 1
    (gen_dir2 / "report.json").write_text(json.dumps(rep), encoding="utf-8")
    result2 = gate.evaluate(rollouts, cases, flag_rows, selected_for(cases), groups_dir=gen_dir2)
    checks2 = {check["name"]: check for check in result2["checks"]}
    assert result2["passed"] is False and checks2["G2.groups_dir_rewards"]["passed"] is False


def test_g3d_reports_non_approvable_contrast_and_approvable_unresolved_fact_rate():
    """C9: informational diagnostics on G3d for non-approvable contrast and UNRESOLVED_FACT flag rate."""
    cases, rollouts, flag_rows = world()
    # Give the first approvable case a unique prompt so its transcript hash doesn't collide with other approvable rows,
    # then flag UNRESOLVED_FACT on one of its two gate-passing approvable answers.
    approvable_id = next(c["id"] for c in cases if "-approvable-" in c["id"])
    unique_prompt = f"{PROMPT}\n\nProcesso: {approvable_id}"
    for case in cases:
        if case["id"] == approvable_id:
            case["messages"][0]["content"] = unique_prompt
    for row in rollouts:
        if row["case_id"] == approvable_id:
            row["prompt"] = [{"role": "user", "content": unique_prompt}]
    for row in flag_rows:
        if row["case_id"] == approvable_id:
            row["prompt"] = [{"role": "user", "content": unique_prompt}]
            row["flags"] = [flags((sr.UNRESOLVED_FACT,)), flags(), flags(), flags()]
    result = gate.evaluate(rollouts, cases, flag_rows, selected_for(cases))
    assert result["passed"] is True
    g3d = next(check for check in result["checks"] if check["name"] == "G3d.arm_divergence")["value"]
    sub = g3d["non_approvable_and_insufficient"]
    # world() has (10 not_approvable + 4 insufficient_information) * 2 countries = 28 non-approvable groups (out of 32)
    assert g3d["groups"] == 32
    assert sub["groups"] == 28
    assert sub["best_differs"] == 20
    assert sub["best_differs_share"] == pytest.approx(20 / 28)
    assert sub["median_abs_gap"] > 0.05
    # 4 approvable groups * 2 gate-passing approvable answers each = 8; 1 flagged on UNRESOLVED_FACT -> 1/8
    uf = g3d["approvable_unresolved_fact"]
    assert uf["gate_passing_approvable"] == 8
    assert uf["flagged"] == 1
    assert uf["flag_rate"] == pytest.approx(1 / 8)
