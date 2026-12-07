"""Regression tests for the build_groups review findings (#6, #7, #13, #15, #17)."""

import copy
import json
import subprocess
import sys

import build_groups as bg
from conftest import RL_DIR, good_final, history_for, make_case, make_rollout, wc_row, write_jsonl, wrong_overall_final
from lookup_tool import TOOL_SCHEMA

G = 4


def word_counter(messages, tools):
    """A cheap stand-in for a chat-template tokenizer: words in the rendered messages and tools."""
    return len(json.dumps([messages, tools]).split())


def priced(rollout):
    return wc_row(bg.to_unscored_rows([rollout])[0], [1.0] * G)


def one_case(case_id="c-0", kind="clean", split="train", extra_doc=""):
    case = make_case(case_id, kind, split=split, extra_doc=extra_doc)
    rollout = make_rollout(case, [good_final(case)] * G)
    return case, rollout


# ------------------------------------------------------------------ #7 tool schema


def test_tool_schema_travels_with_prepared_and_arm_rows():
    case, rollout = one_case("tools-0")
    prepared = bg.to_unscored_rows([rollout])
    assert prepared[0]["tools"] == [TOOL_SCHEMA]

    arm_a, arm_b, report = bg.merge([rollout], [case], [priced(rollout)])
    assert report["kept"] == 1
    for row in arm_a + arm_b:
        assert set(row) == {"prompt", "completions", "rewards", "tools"}
        assert row["tools"] == [TOOL_SCHEMA]
    assert arm_a[0]["tools"] == arm_b[0]["tools"]


# ------------------------------------------------------- #13 transcript matching


def test_wc_row_from_another_lookup_history_is_not_used():
    case, rollout = one_case("history-0")
    other_prompt = history_for(case, rule_id="r-2")
    completions = [[{"role": "assistant", "content": text}] for text in rollout["completions"]]
    stale = wc_row({"case_id": case["id"], "prompt": other_prompt, "completions": completions}, [1.0] * G)

    arm_a, arm_b, report = bg.merge([rollout], [case], [stale])
    assert arm_a == arm_b == [] and report["kept"] == 0
    assert report["dropped"]["incomplete_wc"] == 1


def test_wc_duplicate_hash_with_different_rewards_is_ambiguous():
    case, rollout = one_case("wc-amb-0")
    unscored = bg.to_unscored_rows([rollout])[0]
    wc = [wc_row(unscored, [1.0] * G), wc_row(unscored, [0.0] * G)]

    arm_a, arm_b, report = bg.merge([rollout], [case], wc)
    assert arm_a == arm_b == [] and report["kept"] == 0
    assert report["dropped"]["ambiguous_wc"] == 1


def test_wc_duplicate_hash_with_identical_rewards_counts_once():
    case, rollout = one_case("wc-same-0")
    unscored = bg.to_unscored_rows([rollout])[0]
    wc = [wc_row(unscored, [1.0] * G), wc_row(unscored, [1.0] * G)]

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
    write_jsonl(wp, [wc_row(bg.to_unscored_rows([rollout])[0], [1.0] * 2)])
    arms = tmp_path / "arms"
    base = ["merge", "--rollouts", str(rp), "--cases", str(cp), "--wc-scored",
            str(wp), "--out-dir", str(arms)]

    assert bg.main([*base, "--group-size", "2"]) == 0
    assert (arms / "arm_a.jsonl").exists() and (arms / "arm_b.jsonl").exists()

    default = tmp_path / "default"
    base[base.index(str(arms))] = str(default)
    assert bg.main(base) == 1
    assert "no groups kept" in capsys.readouterr().err
    assert not (default / "arm_a.jsonl").exists() and not (default / "arm_b.jsonl").exists()
    report = json.loads((default / "report.json").read_text(encoding="utf-8"))
    assert report["kept"] == 0 and report["group_size"] == 4


def test_cli_max_prompt_tokens_without_tokenizer_exits_2(tmp_path):
    out = tmp_path / "arms"
    proc = subprocess.run(
        [sys.executable, "build_groups.py", "merge", "--rollouts", "r", "--cases", "c",
         "--wc-scored", "w", "--out-dir", str(out), "--max-prompt-tokens", "100"],
        cwd=RL_DIR, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 2 and "--tokenizer" in proc.stderr
    assert not out.exists()


# ---------------------------------------------------------- #6 prompt length cap


def test_overlength_groups_drop_from_both_arms_and_are_reported():
    short_case, short_rollout = one_case("len-short-0")
    long_case, long_rollout = one_case("len-long-0", extra_doc=" ".join(["padding"] * 300))
    wc = [priced(short_rollout), priced(long_rollout)]
    short_tokens = word_counter(short_rollout["prompt"], [TOOL_SCHEMA])
    long_tokens = word_counter(long_rollout["prompt"], [TOOL_SCHEMA])
    assert long_tokens > short_tokens + 1
    cap = short_tokens + 1

    arm_a, arm_b, report = bg.merge(
        [short_rollout, long_rollout], [short_case, long_case], wc,
        token_counter=word_counter, max_prompt_tokens=cap,
    )

    assert report["dropped"]["overlength"] == 1 and report["kept"] == 1
    assert [row["prompt"] for row in arm_a] == [short_rollout["prompt"]]
    assert [row["prompt"] for row in arm_b] == [row["prompt"] for row in arm_a]
    assert report["lengths"] == {
        "counted": 1,
        "max_prompt_tokens_seen": short_tokens,
        "mean_prompt_tokens": short_tokens,
        "max_completion_tokens_seen": word_counter(
            [{"role": "assistant", "content": good_final(short_case)}], []
        ),
        "cap": cap,
    }


def test_length_is_null_and_not_dropped_without_both_settings():
    case, rollout = one_case("len-unmeasured-0", extra_doc=" ".join(["padding"] * 300))
    _, _, report = bg.merge([rollout], [case], [priced(rollout)], token_counter=word_counter)
    assert report["lengths"] is None and report["dropped"]["overlength"] == 0 and report["kept"] == 1

    _, _, report = bg.merge([rollout], [case], [priced(rollout)])
    assert report["lengths"] is None and report["kept"] == 1


def test_token_counter_renders_with_thinking_off(monkeypatch):
    """The cap is counted on the render the collector served with (enable_thinking=False)."""
    import sys
    import types

    import build_groups as bg

    calls = []

    class FakeTokenizer:
        @classmethod
        def from_pretrained(cls, path):
            return cls()

        def apply_chat_template(self, messages, **kwargs):
            calls.append(kwargs)
            return [0, 1, 2]

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoTokenizer=FakeTokenizer))
    count = bg._token_counter_from_path("/nowhere")
    assert count([{"role": "user", "content": "x"}], [{"type": "function"}]) == 3
    assert calls[0]["enable_thinking"] is False and calls[0]["tools"] and calls[0]["add_generation_prompt"] is True
