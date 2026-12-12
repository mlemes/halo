# SPDX-License-Identifier: Apache-2.0
"""Focused checks for ``research/replay_rewards.py``: the credit variants, the joined gold and Halo's advantages.

The fixtures are the schemas ``build_groups``/``select_groups`` read: a case row whose ``messages[1]`` holds the
gold as JSON, and a rollout row of four completion strings. pytest is not installed in every checkout, so the
checks are plain asserts and the file also runs as a script (``python3 helper_tests/test_helper_replay_rewards.py``).
"""
import contextlib
import json
import math
import sys
import tempfile
import types
from pathlib import Path

RL_DIR = Path(__file__).resolve().parents[1]
for _path in (str(RL_DIR), str(RL_DIR / "research")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import replay_rewards as rr  # noqa: E402
import soft_reward as sr  # noqa: E402


@contextlib.contextmanager
def _v2_credit_for_replay():
    """``research/replay_rewards.py`` (out of V3 scope) cross-checks ``sr.score_answer`` against ``rr.CREDIT_OLD``;
    pin ``sr.CREDIT`` during its unit tests so the historical replay script is tested on the V2 tuple it expects."""
    saved = sr.CREDIT
    sr.CREDIT = rr.CREDIT_OLD
    try:
        yield
    finally:
        sr.CREDIT = saved


try:
    import pytest as _pytest
except ImportError:
    _pytest = None

if _pytest is not None:
    @_pytest.fixture(autouse=True)
    def _pin_v2_credit_for_replay():
        with _v2_credit_for_replay():
            yield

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
# The gold's gap: same clause and provision, so the pair matches strictly (level 3), but a different question, so
# the task score's per-pair check refuses it and it never earns level-4 credit.
MISSING = {
    "type": "insufficient_information",
    "clause_id": "c-2",
    "document_evidence_ids": [],
    "provision_ids": ["r-1"],
    "question": "Qual é a taxa?",
}
OTHER_QUESTION = {
    "type": "insufficient_information",
    "clause_id": "c-2",
    "document_evidence_ids": [],
    "provision_ids": ["r-1"],
    "question": "Quem é o custodiante?",
}
GOLDS = {
    "not_approvable": {"overall": "not_approvable", "findings": [CONFLICT]},
    "insufficient_information": {"overall": "insufficient_information", "findings": [MISSING]},
    "approvable": {"overall": "approvable", "findings": []},
}
RIGHT = {
    "not_approvable": ([CONFLICT], "not_approvable"),
    "insufficient_information": ([MISSING], "insufficient_information"),
    "approvable": ([], "approvable"),
}
# A confidently wrong verdict per gold: an approvable claim for a filing with a conflict, and a conflict claim for
# a clean one, so every group has a spread and money is on the wrong verdict somewhere.
WRONG = {
    "not_approvable": ([], "approvable"),
    "insufficient_information": ([CONFLICT], "not_approvable"),
    "approvable": ([CONFLICT], "not_approvable"),
}
LEVEL_THREE = ([OTHER_QUESTION], "insufficient_information")
# A level-2 conflict pair: the same span and clause, but no provision in common, so the lenient match holds and the
# strict one does not. Its credit is 0.5 of one pair, which under v2_current equals a level-4 pair diluted by two
# junk findings (2 * 1.0 / 4 with the junk ones counted in the denominator) -- a tie the strict credit breaks.
LEVEL_TWO = dict(CONFLICT, provision_ids=[])
JUNK = dict(CONFLICT, edit={"current_span": "nothing here", "replacement_span": "other text"})


def raw(answer) -> str:
    findings, overall = answer
    return json.dumps({"overall": overall, "findings": findings})


def case_row(case_id, verdict, country="BR"):
    """A train case row in the schema ``task_score.case_gold``/``case_prompt`` read.

    The prompt carries the case ID, as a real filing does: ``transcript_hash`` covers the prompt, so two cases with
    one prompt and one set of completions would be one transcript and one White Circle row.
    """
    return {
        "id": case_id,
        "split": "train",
        "country": country,
        "version": "v1",
        "version_label": "v1",
        "source_sha256": f"source-{case_id}",
        "messages": [
            {"role": "user", "content": f"{PROMPT}\n\nProcesso: {case_id}"},
            {"role": "assistant", "content": json.dumps(GOLDS[verdict])},
        ],
    }


def rollout_row(case, answers):
    """A rollout row of four completions, prompted exactly as the case is."""
    return {
        "case_id": case["id"],
        "prompt": [{"role": "user", "content": case["messages"][0]["content"]}],
        "completions": [raw(answer) for answer in answers],
    }


def flags_row(rollout, flagged=()):
    return {
        "case_id": rollout["case_id"],
        "prompt": rollout["prompt"],
        "completions": rollout["completions"],
        "flags": [{policy: policy in flagged for policy in sr.POLICIES} for _ in rollout["completions"]],
    }


def world():
    """One mixed group per gold verdict in two countries: spread in every setting, a wrong verdict in each."""
    cases, rollouts = [], []
    for country in ("BR", "US"):
        for verdict in ("not_approvable", "insufficient_information", "approvable"):
            case = case_row(f"{country}-{verdict}", verdict, country)
            answers = [RIGHT[verdict], RIGHT[verdict], WRONG[verdict], WRONG[verdict]]
            cases.append(case)
            rollouts.append(rollout_row(case, answers))
    return cases, rollouts


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


def close(left, right, tolerance=1e-9) -> bool:
    return abs(left - right) <= tolerance


@contextlib.contextmanager
def halo_stub(compute):
    """Stand in for ``halo.trainers.grpo.objective.advantages`` so the routing can be checked without torch.

    ``compute=None`` leaves the name out, which makes the ``from ... import`` fail as it does in a checkout
    without the trainer, so the refusal path is checked too.
    """
    names = ["halo", "halo.trainers", "halo.trainers.grpo", "halo.trainers.grpo.objective",
             "halo.trainers.grpo.objective.advantages"]
    saved = {name: sys.modules.get(name) for name in names}
    try:
        for name in names[:-1]:
            package = types.ModuleType(name)
            package.__path__ = []
            sys.modules[name] = package
        module = types.ModuleType(names[-1])
        if compute is not None:
            module.compute_group_advantages = compute
        sys.modules[names[-1]] = module
        yield
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


# ------------------------------------------------------------------ the credit variants


def test_the_old_credit_is_the_committed_tuple_and_reproduces_score_answers_soft():
    assert rr.CREDIT_OLD == sr.CREDIT
    for answer, verdict in ((RIGHT["not_approvable"], "not_approvable"),
                            (LEVEL_THREE, "insufficient_information")):
        scored = sr.score_answer(raw(answer), GOLDS[verdict], PROMPT)
        assert close(rr.soft_with_credit(rr.CREDIT_OLD, scored), scored["soft"]), scored
    # an unparseable answer has no soft F1, as score_answer reports; an empty pair of finding lists has 1.0
    assert rr.soft_with_credit(rr.CREDIT_OLD, sr.score_answer("not json", GOLDS["approvable"], PROMPT)) == 0.0
    empty = sr.score_answer(raw(([], "approvable")), GOLDS["approvable"], PROMPT)
    assert rr.soft_with_credit(rr.CREDIT_STRICT, empty) == 1.0


def test_strict_credit_lowers_an_l3_only_answer_and_leaves_an_l4_one_alone():
    gold = GOLDS["insufficient_information"]
    scored, failed = rr.evaluate(raw(LEVEL_THREE), gold, PROMPT)
    assert not failed and scored["levels"] == [("insufficient_information", 3)]
    assert scored["right"] is True
    # soft = 2 * credit(L3) / (1 predicted + 1 gold): 0.75 under the committed credit, 0.35 under the strict one
    assert close(scored["rewards"]["v2_current"], 0.3 + 0.7 * 0.75)
    assert close(scored["rewards"]["v2_strict"], 0.3 + 0.7 * 0.35)
    assert close(scored["rewards"]["old_v1"], 0.3 + 0.7 * 0.75)

    best, _failed = rr.evaluate(raw(RIGHT["insufficient_information"]), gold, PROMPT)
    assert best["levels"] == [("insufficient_information", 4)]
    assert close(best["rewards"]["v2_current"], 1.0) and close(best["rewards"]["v2_strict"], 1.0)

    # the gate is the committed one: a right verdict with nothing to back it earns nothing in both V2 settings
    unsupported, _failed = rr.evaluate(raw(([], "not_approvable")), GOLDS["not_approvable"], PROMPT)
    assert unsupported["rewards"]["v2_current"] == 0.0 and unsupported["rewards"]["v2_strict"] == 0.0
    # ... while the ungated old setting still pays the verdict term
    assert close(unsupported["rewards"]["old_v1"], 0.3 + 0.7 * 0.0)


def test_the_gold_comes_from_the_joined_case_not_from_the_answer():
    """One answer text, two cases: only the case's own gold decides the verdict term."""
    answer = raw(([CONFLICT], "not_approvable"))
    matching, _failed = rr.evaluate(answer, GOLDS["not_approvable"], PROMPT)
    contradicting, _failed = rr.evaluate(answer, GOLDS["approvable"], PROMPT)
    assert matching["right"] is True and matching["rewards"]["v2_current"] == 1.0
    assert contradicting["right"] is False and contradicting["rewards"]["v2_current"] == 0.0


def test_the_report_never_takes_the_answers_verdict_as_the_gold():
    """A group whose four completions all claim ``not_approvable`` for an ``approvable`` case reads no right answer."""
    case = case_row("BR-approvable", "approvable")
    rollout = rollout_row(case, [([CONFLICT], "not_approvable")] * 4)
    report = rr.replay([rollout], [case], skip_advantages=True)
    cell = report["rewards"]["v2_current"]
    assert set(cell["by_gold_verdict"]) == {"approvable"}
    assert cell["all"]["verdict_right"]["answers"] == 0
    assert cell["all"]["verdict_wrong"]["answers"] == 4
    assert cell["all"]["spread_positive"] == 0


# ------------------------------------------------------------------ the metrics


def test_levels_are_counted_per_finding_type_with_l3_and_l4_apart():
    case = case_row("BR-insufficient_information", "insufficient_information")
    rollout = rollout_row(case, [RIGHT["insufficient_information"], LEVEL_THREE, LEVEL_THREE,
                                 WRONG["insufficient_information"]])
    report = rr.replay([rollout], [case], skip_advantages=True)
    levels = report["levels"]["insufficient_information"]
    assert (levels["L3"], levels["L4"]) == (2, 1) and levels["matched_pairs"] == 3
    assert close(levels["L3_share"], 2 / 3) and close(levels["L4_share"], 1 / 3)
    assert report["levels"]["all"]["matched_pairs"] == 3


def test_kendall_tau_b_handles_ties_and_the_best_index():
    assert rr.kendall_tau_b([0.0, 0.5, 0.9, 1.0], [0.0, 0.5, 0.9, 1.0]) == 1.0
    assert rr.kendall_tau_b([0.0, 0.5, 0.9, 1.0], [1.0, 0.9, 0.5, 0.0]) == -1.0
    assert rr.kendall_tau_b([0.5, 0.5, 0.5, 0.5], [1.0, 0.9, 0.5, 0.0]) == 0.0
    assert rr.kendall_tau_b([0.0], [1.0]) == 0.0
    # 2 concordant pairs and 1 pair tied on the left: (2 - 0) / sqrt((3 - 1) * (3 - 0))
    assert close(rr.kendall_tau_b([0.0, 1.0, 1.0], [0.0, 0.5, 1.0]), 2.0 / math.sqrt(6))
    assert rr._best([0.5, 1.0, 1.0]) == 1 and rr._best([1.0, 0.5]) == 0 and rr._best([]) is None


def test_a_ranking_change_and_its_tau_are_reported():
    """The strict credit breaks a tie the current one leaves, so the reported best answer moves."""
    case = case_row("BR-not_approvable", "not_approvable")
    tied = ([LEVEL_TWO], "not_approvable")            # soft 2 * 0.5 / 2 = 0.5, so 0.65
    diluted = ([CONFLICT, JUNK, JUNK], "not_approvable")  # soft 2 * 1.0 / 4 = 0.5, so 0.65 too
    rollout = rollout_row(case, [tied, diluted, WRONG["not_approvable"], WRONG["not_approvable"]])
    report = rr.replay([rollout], [case], skip_advantages=True)
    ranking = report["ranking"]["all"]
    assert ranking["groups"] == 1 and ranking["left"] == "v2_current" and ranking["right"] == "v2_strict"
    assert ranking["best_changes"] == 1  # 0.65 / 0.65 -> 0.35 / 0.65: the second answer is now the best one
    assert close(ranking["mean_kendall_tau_b"], 4.0 / math.sqrt(20.0))  # 4 concordant pairs, 2 ties on the left
    assert ranking["groups_below_perfect"] == 1 and ranking["discordant_pairs"] == 0
    assert report["rewards"]["v2_current"]["all"]["spread_positive"] == 1


# ------------------------------------------------------------------ Halo's advantages


def test_the_advantages_are_halos_function_and_land_in_the_report():
    calls = []

    def compute(rewards, method, emphasis):
        calls.append((list(rewards), method, emphasis))
        return [index + 1.0 for index in range(len(rewards))]

    cases, rollouts = world()
    with halo_stub(compute):
        report = rr.replay(rollouts, cases, skip_advantages=False)

    assert report["advantages"]["halo"]["function"].endswith("compute_group_advantages")
    assert {method for _rewards, method, _emphasis in calls} == {"quantile_norm", "z_norm"}
    assert {emphasis for _rewards, _method, emphasis in calls} == {1.0}
    # one call per group and method under each of the run's two settings; the old run has no selected group here
    assert len(calls) == 6 * 2 * 2
    run = next(run for run in report["runs"] if run["label"] == "all_groups")
    cells = run["advantages"]["v2_current"]["z_norm"]["by_cell"]
    # every fixture group is [right, right, wrong, wrong], so the earlier answers are the agreeing ones
    assert cells["not_approvable|not_approvable"]["answers"] == 4  # two countries, two agreeing answers each
    assert cells["approvable|approvable"]["answers"] == 4
    assert close(cells["not_approvable|not_approvable"]["mean_advantage"], 1.5)
    assert close(cells["approvable|not_approvable"]["mean_advantage"], 3.5)
    assert close(run["advantages"]["v2_current"]["z_norm"]["agree"]["mean_advantage"], 1.5)
    assert close(run["advantages"]["v2_current"]["z_norm"]["disagree"]["mean_advantage"], 3.5)

    # the group handed to Halo carries the setting's own rewards, not one setting's reused for both
    case = case_row("BR-insufficient_information", "insufficient_information")
    rollout = rollout_row(case, [RIGHT["insufficient_information"], LEVEL_THREE,
                                 WRONG["insufficient_information"], WRONG["insufficient_information"]])
    calls.clear()
    with halo_stub(compute):
        rr.replay([rollout], [case], skip_advantages=False)
    handed = [rewards for rewards, _method, _emphasis in calls]
    assert handed[0] == [1.0, 0.3 + 0.7 * 0.75, 0.0, 0.0]  # v2_current, quantile_norm
    assert handed[1] == handed[0]  # z_norm of the same setting
    assert handed[2] == [1.0, 0.3 + 0.7 * 0.35, 0.0, 0.0]  # v2_strict, quantile_norm
    assert handed[3] == handed[2]


def test_a_checkout_without_halo_refuses_the_advantages_and_skip_records_it():
    with halo_stub(None):
        try:
            rr.halo_advantage_function()
        except rr.HaloUnavailable as error:
            assert "halo.trainers.grpo.objective.advantages" in str(error)
            assert "--skip-advantages" in str(error)
        else:
            raise AssertionError("a missing Halo module must refuse, not fall back to a local formula")
    cases, rollouts = world()
    report = rr.replay(rollouts, cases, skip_advantages=True)
    assert "skipped" in report["advantages"] and "runs" not in report["advantages"]
    assert [run["label"] for run in report["runs"]] == ["old_selected", "all_groups"]


# ------------------------------------------------------------------ the CLI


def test_arm_b_is_priced_only_where_a_valid_flag_row_exists():
    cases, rollouts = world()
    flags = [flags_row(rollout, flagged=()) for rollout in rollouts]
    # one row is one policy short on every completion, so build_groups._valid_flags refuses it for that group only
    flags[1] = dict(flags[1])
    flags[1]["flags"] = [
        {policy: False for policy in sr.POLICIES if policy not in sr.applicable_policies(final)[:1]}
        for final in flags[1]["completions"]
    ]
    report = rr.replay(rollouts, cases, flags=flags, skip_advantages=True)
    assert report["inputs"]["flags_read"] is True
    assert report["inputs"]["dropped"] == {"bad_flags": 1}
    assert report["rewards"]["old_v1"]["all"]["groups"] == 6
    assert report["rewards"]["old_additive_b"]["all"]["groups"] == 5
    assert report["rewards"]["v2_current_b"]["all"]["groups"] == 5
    # a group without flags keeps its arm A answers and adds none for arm B
    groups, _loaded = rr.load_groups(rollouts, cases, flags)
    unpriced = next(group for group in groups if group["case_id"] == rollouts[1]["case_id"])
    assert all("v2_current_b" not in answer["rewards"] for answer in unpriced["answers"])
    # with no flag the current arm B is arm A, and a clear flag row makes the old additive arm B equal to it too
    for group in groups:
        if all("v2_current_b" in answer["rewards"] for answer in group["answers"]):
            for answer in group["answers"]:
                assert close(answer["rewards"]["old_additive_b"], answer["rewards"]["old_v1"])
                assert close(answer["rewards"]["v2_current_b"], answer["rewards"]["v2_current"])


def test_the_cli_writes_both_reports_and_the_selected_run():
    cases, rollouts = world()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        rollouts_path = write_jsonl(root / "rollouts.jsonl", rollouts)
        cases_path = write_jsonl(root / "cases.jsonl", cases)
        selected = root / "selected.txt"
        selected.write_text(f"{cases[0]['id']}\n", encoding="utf-8")
        out = root / "out"
        assert rr.main(["--rollouts", str(rollouts_path), "--cases", str(cases_path), "--out-dir", str(out),
                        "--old-selected", str(selected), "--skip-advantages"]) == 0
        report = json.loads((out / "replay_rewards.json").read_text(encoding="utf-8"))
        assert report["inputs"]["kept"] == 6 and report["inputs"]["flags_read"] is False
        assert set(report["rewards"]) == set(rr.SETTINGS)
        assert set(report["rewards"]["v2_current"]["by_country"]) == {"BR", "US"}
        assert set(report["rewards"]["v2_current"]["by_gold_verdict"]) == set(rr.GOLD_VERDICTS)
        assert report["rewards"]["old_additive_b"]["all"]["groups"] == 0  # no flags, so no arm B denominators
        assert report["advantages"]["skipped"]
        # skipping the advantages keeps the two replays and their reward blocks
        old, current = report["runs"]
        assert (old["label"], old["cases"]) == ("old_selected", 1) and "advantages" not in old
        assert old["rewards"]["old_v1"]["groups"] == 1
        assert current["label"] == "all_groups" and current["rewards"]["v2_strict"]["groups"] == 6
        markdown = (out / "replay_rewards.md").read_text(encoding="utf-8")
        assert "Skipped" in markdown and "## 5." in markdown
        groups, loaded = rr.load_groups(rollouts, cases, old_ids={cases[0]["id"]})
        assert loaded["kept"] == 6 and sum(1 for group in groups if group["selected"]) == 1


def test_the_selected_run_uses_the_old_settings_and_only_the_selected_groups():
    calls = []

    def compute(rewards, method, emphasis):
        calls.append(method)
        return list(rewards)

    cases, rollouts = world()
    with halo_stub(compute):
        report = rr.replay(rollouts, cases, old_ids={cases[0]["id"]}, skip_advantages=False)
    old, current = report["runs"]
    assert old["label"] == "old_selected" and old["cases"] == 1
    assert old["settings"] == ["old_v1", "old_additive_b"]
    assert old["advantages"]["old_v1"]["quantile_norm"]["groups"] == 1
    assert close(old["rewards"]["old_v1"]["groups"], 1)  # the selection, not the whole pool
    assert old["advantages"]["old_additive_b"]["z_norm"]["groups"] == 0  # no flag rows in this fixture
    assert current["label"] == "all_groups" and current["cases"] == 6
    assert current["settings"] == ["v2_current", "v2_strict"]


def test_the_markdown_repeats_only_numbers_the_json_holds():
    cases, rollouts = world()
    report = rr.replay(rollouts, cases, skip_advantages=True)
    text = rr.markdown(report)
    for heading in ("## 1.", "## 2.", "## 3.", "## 4.", "## 5."):
        assert heading in text
    assert "skipped" in text.lower() or "Skipped" in text
    assert f"{report['inputs']['kept']} of {report['inputs']['read']} groups priced" in text
    assert "| `v2_strict` |" in text


if __name__ == "__main__":
    checks = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    with _v2_credit_for_replay():
        for check in checks:
            check()
            print(f"ok  {check.__name__}")
    print(f"{len(checks)} checks passed")
