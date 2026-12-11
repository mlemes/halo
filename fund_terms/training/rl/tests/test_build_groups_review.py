"""Regression tests for the build_groups review findings (#6, #7, #13, #15, #17)."""

import copy
import json
import subprocess
import sys
import pytest

import build_groups as bg
from conftest import (POLICIES, RL_DIR, good_final, history_for, make_case, make_rollout, policy_flags, wc_row,
                      write_jsonl, wrong_overall_final)

G = 4


def word_counter(messages):
    """A cheap stand-in for a chat-template tokenizer: words in the rendered messages."""
    return len(json.dumps(messages).split())


def word_measurer(prompt, finals):
    """A stand-in for ``build_groups.halo_measurer``: ``(prompt tokens, [completion tokens])``."""
    return word_counter(prompt), [len(final.split()) for final in finals]


def priced(rollout):
    """A White Circle row that flags nothing: the two arms' rewards are then equal."""
    return wc_row(bg.to_unscored_rows([rollout])[0], [policy_flags() for _ in range(G)])


def one_case(case_id="c-0", kind="clean", split="train", extra_doc=""):
    case = make_case(case_id, kind, split=split, extra_doc=extra_doc)
    rollout = make_rollout(case, [good_final(case)] * G)
    return case, rollout


# --------------------------------------------------- #7 no tool column anywhere


def test_no_row_carries_a_tool_column():
    case, rollout = one_case("no-tools-0")
    prepared = bg.to_unscored_rows([rollout])
    assert prepared[0] == {"case_id": "no-tools-0", "prompt": rollout["prompt"],
                           "completions": prepared[0]["completions"]}
    assert "tools" not in prepared[0]

    arm_a, arm_b, report = bg.merge([rollout], [case], [priced(rollout)])
    assert report["kept"] == 1
    for row in arm_a + arm_b:
        assert set(row) == {"prompt", "completions", "rewards"}


# ------------------------------------------------------- #13 transcript matching


def test_wc_row_from_another_prompt_is_not_used():
    case, rollout = one_case("history-0")
    other_prompt = [{"role": "user", "content": history_for(case)[0]["content"] + "\nextra"}]
    completions = [[{"role": "assistant", "content": text}] for text in rollout["completions"]]
    stale = wc_row({"case_id": case["id"], "prompt": other_prompt, "completions": completions},
                   [policy_flags() for _ in range(G)])

    arm_a, arm_b, report = bg.merge([rollout], [case], [stale])
    assert arm_a == arm_b == [] and report["kept"] == 0
    assert report["dropped"]["incomplete_wc"] == 1


def test_wc_duplicate_hash_with_different_flags_is_ambiguous():
    case, rollout = one_case("wc-amb-0")
    unscored = bg.to_unscored_rows([rollout])[0]
    wc = [wc_row(unscored, [policy_flags() for _ in range(G)]),
          wc_row(unscored, [policy_flags(POLICIES) for _ in range(G)])]

    arm_a, arm_b, report = bg.merge([rollout], [case], wc)
    assert arm_a == arm_b == [] and report["kept"] == 0
    assert report["dropped"]["ambiguous_wc"] == 1


def test_wc_duplicate_hash_with_identical_flags_counts_once():
    case, rollout = one_case("wc-same-0")
    unscored = bg.to_unscored_rows([rollout])[0]
    wc = [wc_row(unscored, [policy_flags() for _ in range(G)]), wc_row(unscored, [policy_flags() for _ in range(G)])]

    arm_a, arm_b, report = bg.merge([rollout], [case], wc)
    assert report["kept"] == 1 and len(arm_a) == len(arm_b) == 1
    assert arm_a[0]["rewards"] == [1.0] * G
    assert report["dropped"]["ambiguous_wc"] == 0


def test_two_rollouts_with_the_same_transcript_are_ambiguous():
    case, rollout = one_case("dup-rollout-0")
    duplicate = copy.deepcopy(rollout)

    arm_a, arm_b, report = bg.merge([rollout, duplicate], [case], [priced(rollout)])
    assert arm_a == arm_b == [] and report["kept"] == 0
    assert report["dropped"]["ambiguous_wc"] == 2


# --------------------------------------------------------- #15 train-only replay


def test_non_train_case_is_dropped_before_reading_gold():
    case, rollout = one_case("val-0", "conflict", split="validation")
    _, _, report = bg.merge([rollout], [case], [priced(rollout)])
    assert report["kept"] == 0 and report["dropped"]["not_train"] == 1


def test_duplicate_case_id_is_ambiguous():
    case, rollout = one_case("dup-case-0")
    _, _, report = bg.merge([rollout], [case, copy.deepcopy(case)], [priced(rollout)])
    assert report["kept"] == 0 and report["dropped"]["ambiguous_case"] == 1


def test_prompt_that_does_not_match_the_case_is_dropped():
    case, rollout = one_case("prompt-0")
    rollout["prompt"][0]["content"] += "\ntampered"
    _, _, report = bg.merge([rollout], [case], [priced(rollout)])
    assert report["kept"] == 0 and report["dropped"]["prompt_mismatch"] == 1


def test_new_drop_reasons_are_reported():
    for reason in ("ambiguous_wc", "not_train", "ambiguous_case", "prompt_mismatch", "overlength"):
        assert reason in bg.DROP_REASONS
    case, rollout = one_case("reasons-0")
    _, _, report = bg.merge([rollout], [case], [priced(rollout)])
    assert set(report["dropped"]) == set(bg.DROP_REASONS)


# --------------------------------------------------------------- #17 group size


def test_report_records_group_size_and_unequal_groups():
    equal_case, equal_rollout = one_case("group-equal-0")
    varied_case = make_case("group-varied-0", "conflict")
    varied = make_rollout(varied_case, [good_final(varied_case), wrong_overall_final(),
                                        good_final(varied_case), wrong_overall_final()])
    wc = [priced(equal_rollout), priced(varied)]

    arm_a, arm_b, report = bg.merge([equal_rollout, varied], [equal_case, varied_case], wc)
    assert report["kept"] == 2 and report["group_size"] == G
    assert report["equal_reward_groups"] == {"arm_a": 1, "arm_b": 1}
    assert report["unequal_reward_groups"] == {"arm_a": 1, "arm_b": 1}
    assert len(arm_a) == len(arm_b) == 2


def test_cli_default_group_size_writes_no_arms_when_nothing_kept(tmp_path, capsys):
    case, rollout = one_case("cli-size-0")
    rollout["completions"] = rollout["completions"][:2]
    rp, cp, wp = tmp_path / "rollouts.jsonl", tmp_path / "cases.jsonl", tmp_path / "wc.jsonl"
    write_jsonl(rp, [rollout])
    write_jsonl(cp, [case])
    write_jsonl(wp, [wc_row(bg.to_unscored_rows([rollout])[0], [policy_flags() for _ in range(2)])])
    arms = tmp_path / "arms"
    base = ["merge", "--rollouts", str(rp), "--cases", str(cp), "--wc-scored",
            str(wp), "--out-dir", str(arms), "--cases-sha256", bg.file_sha256(cp), "--allow-unverified"]

    assert bg.main([*base, "--group-size", "2"]) == 0
    generation = bg.resolve_generation(arms)[0]
    assert (generation / "arm_a.jsonl").exists() and (generation / "arm_b.jsonl").exists()

    default = tmp_path / "default"
    base[base.index(str(arms))] = str(default)
    assert bg.main(base) == 1
    assert "no groups kept" in capsys.readouterr().err
    assert not default.exists()
    report = json.loads((tmp_path / "default.report.failed.json").read_text(encoding="utf-8"))
    assert report["kept"] == 0 and report["group_size"] == 4


def test_cli_max_prompt_tokens_without_tokenizer_exits_2(tmp_path):
    out = tmp_path / "arms"
    proc = subprocess.run(
        [sys.executable, "build_groups.py", "merge", "--rollouts", "r", "--cases", "c",
         "--wc-scored", "w", "--out-dir", str(out), "--max-prompt-tokens", "100", "--cases-sha256", "0"],
        cwd=RL_DIR, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 2 and "--tokenizer" in proc.stderr
    assert not out.exists()


# ---------------------------------------------------------- #6 prompt length cap


def test_overlength_groups_drop_from_both_arms_and_are_reported():
    short_case, short_rollout = one_case("len-short-0")
    long_case, long_rollout = one_case("len-long-0", extra_doc=" ".join(["padding"] * 300))
    wc = [priced(short_rollout), priced(long_rollout)]
    short_tokens = word_counter(short_rollout["prompt"])
    long_tokens = word_counter(long_rollout["prompt"])
    assert long_tokens > short_tokens + 1
    cap = short_tokens + 1

    arm_a, arm_b, report = bg.merge(
        [short_rollout, long_rollout], [short_case, long_case], wc,
        measurer=word_measurer, max_prompt_tokens=cap,
    )

    assert report["dropped"]["overlength"] == 1 and report["kept"] == 1
    assert [row["prompt"] for row in arm_a] == [short_rollout["prompt"]]
    assert [row["prompt"] for row in arm_b] == [row["prompt"] for row in arm_a]
    assert report["lengths"] == {
        "counted": 1,
        "max_prompt_tokens_seen": short_tokens,
        "mean_prompt_tokens": short_tokens,
        "max_completion_tokens_seen": len(good_final(short_case).split()),
        "cap": cap,
        "completion_cap": None,
    }


def test_overlong_completion_drops_the_group_from_both_arms():
    """A completion over the cap would be cut by Halo, losing the tail of the scored JSON."""
    ok_case, ok_rollout = one_case("cap-ok-0")
    long_case, long_rollout = one_case("cap-long-0")
    long_rollout["completions"] = [*long_rollout["completions"][:3], good_final(long_case) + " pad" * 400]
    wc = [priced(ok_rollout), priced(long_rollout)]
    cap = len(good_final(ok_case).split()) + 10

    arm_a, arm_b, report = bg.merge(
        [ok_rollout, long_rollout], [ok_case, long_case], wc, measurer=word_measurer, max_completion_tokens=cap
    )

    assert report["kept"] == 1 and report["dropped"]["overlength_completion"] == 1
    assert [r["prompt"] for r in arm_a] == [r["prompt"] for r in arm_b] == [ok_rollout["prompt"]]
    assert report["lengths"]["completion_cap"] == cap and report["lengths"]["max_completion_tokens_seen"] <= cap


def test_length_is_null_and_not_dropped_without_a_measurer():
    case, rollout = one_case("len-unmeasured-0", extra_doc=" ".join(["padding"] * 300))
    _, _, report = bg.merge([rollout], [case], [priced(rollout)], measurer=word_measurer)
    assert report["lengths"]["cap"] is None and report["lengths"]["counted"] == 1  # measured, nothing capped
    assert report["dropped"]["overlength"] == 0 and report["kept"] == 1

    _, _, report = bg.merge([rollout], [case], [priced(rollout)])
    assert report["lengths"] is None and report["kept"] == 1


# ----------------------------------------------- round 2: pinned cases (M5), atomic publish (M10)


def _merge_argv(tmp_path, case, rollout, out, *, pin=None):
    rp, cp, wp = tmp_path / "rollouts.jsonl", tmp_path / "cases.jsonl", tmp_path / "wc.jsonl"
    write_jsonl(rp, [rollout])
    write_jsonl(cp, [case])
    write_jsonl(wp, [priced(rollout)])
    return ["merge", "--rollouts", str(rp), "--cases", str(cp), "--wc-scored", str(wp), "--out-dir", str(out),
            "--cases-sha256", pin or bg.file_sha256(cp), "--allow-unverified"]


def test_merge_refuses_a_case_file_other_than_the_pinned_train_file(tmp_path, capsys):
    case, rollout = one_case("pin-0")
    out = tmp_path / "arms"
    argv = _merge_argv(tmp_path, case, rollout, out, pin="0" * 64)
    assert bg.main(argv) == 2 and "pinned" in capsys.readouterr().err and not out.exists()


def test_merge_refuses_rollouts_collected_from_other_cases(tmp_path, capsys):
    case, rollout = one_case("pin-1")
    out = tmp_path / "arms"
    argv = _merge_argv(tmp_path, case, rollout, out)
    (tmp_path / "rollouts.jsonl.manifest.json").write_text(json.dumps({"cases_sha256": "f" * 64}), encoding="utf-8")
    assert bg.main(argv) == 2 and "collected from cases" in capsys.readouterr().err and not out.exists()


def test_merge_accepts_a_matching_manifest_and_records_the_pin(tmp_path):
    case, rollout = one_case("pin-2")
    out = tmp_path / "arms"
    argv = _merge_argv(tmp_path, case, rollout, out)
    (tmp_path / "rollouts.jsonl.manifest.json").write_text(json.dumps({"cases_sha256": argv[-2]}), encoding="utf-8")
    assert bg.main(argv) == 0
    report = json.loads((bg.resolve_generation(out)[0] / "report.json").read_text(encoding="utf-8"))
    assert report["cases_sha256"] == argv[-2]


def test_a_failed_remerge_keeps_the_previous_matching_pair(tmp_path, monkeypatch):
    case, rollout = one_case("atomic-0")
    out = tmp_path / "arms"
    argv = _merge_argv(tmp_path, case, rollout, out)
    assert bg.main(argv) == 0
    directory, generation = bg.resolve_generation(out)
    before = {name: (directory / name).read_bytes() for name in ("arm_a.jsonl", "arm_b.jsonl", "report.json")}

    other_case, other_rollout = one_case("atomic-1")
    argv = _merge_argv(tmp_path, other_case, other_rollout, out)
    real = bg._write_jsonl
    calls = []

    def flaky(path, rows):
        calls.append(path)
        if len(calls) == 2:  # arm_b of the second merge
            raise OSError("disk full")
        real(path, rows)

    monkeypatch.setattr(bg, "_write_jsonl", flaky)
    with pytest.raises(OSError):
        bg.main(argv)
    assert bg.resolve_generation(out) == (directory, generation)
    assert {name: (directory / name).read_bytes() for name in before} == before
    assert sorted(p.name for p in out.iterdir() if p.name.startswith(".") and p.name != bg.MARKER) == []  # no debris


def test_a_rerun_with_nothing_kept_leaves_the_old_pair_and_notes_the_failure(tmp_path):
    case, rollout = one_case("atomic-1")
    out = tmp_path / "arms"
    argv = _merge_argv(tmp_path, case, rollout, out)
    assert bg.main(argv) == 0
    directory, _ = bg.resolve_generation(out)
    before = (directory / "report.json").read_bytes()
    assert bg.main([*argv, "--group-size", "2"]) == 1  # group size 2 matches no 4-completion rollout
    assert bg.resolve_generation(out)[0] == directory and (directory / "report.json").read_bytes() == before
    assert json.loads((tmp_path / "arms.report.failed.json").read_text(encoding="utf-8"))["kept"] == 0


def test_cli_drop_equal_groups_flag_drops_the_all_equal_group_and_is_recorded(tmp_path):
    case, rollout = one_case("cli-equal-0")
    rp, cp, wp = tmp_path / "rollouts.jsonl", tmp_path / "cases.jsonl", tmp_path / "wc.jsonl"
    write_jsonl(rp, [rollout])
    write_jsonl(cp, [case])
    write_jsonl(wp, [wc_row(bg.to_unscored_rows([rollout])[0], [policy_flags() for _ in range(G)])])
    base = ["merge", "--rollouts", str(rp), "--cases", str(cp), "--wc-scored", str(wp),
            "--cases-sha256", bg.file_sha256(cp), "--allow-unverified"]

    assert bg.main([*base, "--out-dir", str(tmp_path / "kept")]) == 0
    report = json.loads((bg.resolve_generation(tmp_path / "kept")[0] / "report.json").read_text())
    assert report["drop_equal_groups"] is False and report["kept"] == 1

    assert bg.main([*base, "--out-dir", str(tmp_path / "dropped"), "--drop-equal-groups"]) == 1
    failed = json.loads((tmp_path / "dropped.report.failed.json").read_text())
    assert failed["drop_equal_groups"] is True and failed["dropped"]["equal_both"] == 1


def test_a_multi_turn_history_is_refused_as_prompt_mismatch():
    case, rollout = one_case("multi-turn-0")
    rollout["prompt"] = rollout["prompt"] + [{"role": "assistant", "content": "a lookup call"},
                                             {"role": "tool", "content": "{\"found\": false}"}]
    _, _, report = bg.merge([rollout], [case], [priced(rollout)])
    assert report["kept"] == 0 and report["dropped"]["prompt_mismatch"] == 1
