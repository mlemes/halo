# SPDX-License-Identifier: Apache-2.0
"""Focused tests for the memory-test ID picker: ordering, the cap, the train split and the CLI."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import longest_ids  # noqa: E402


def case(case_id, split="train", content=None):
    return {"id": case_id, "split": split, "messages": [{"role": "user", "content": content or case_id}]}


def lengths(mapping):
    """A ``prompt_tokens`` stand-in that reads the user content as its own length."""

    def measure(prompt):
        assert isinstance(prompt, list) and len(prompt) == 1 and prompt[0]["role"] == "user"
        return mapping[prompt[0]["content"]]

    return measure


def test_longest_first_with_ties_by_id():
    cases = [case("b", content="short"), case("a", content="long"), case("c", content="long2")]
    ids = longest_ids.longest_case_ids(cases, lengths({"short": 3, "long": 9, "long2": 9}), cap=100, n=3)
    assert ids == ["a", "c", "b"]


def test_non_train_and_over_cap_are_excluded():
    cases = [case("train-ok", content="ok"), case("val", split="validation", content="ok2"),
             case("test", split="test_oot", content="ok3"), case("over", content="over")]
    measure = lengths({"ok": 5, "ok2": 50, "ok3": 60, "over": 101})
    assert longest_ids.longest_case_ids(cases, measure, cap=100, n=8) == ["train-ok"]


def test_the_cap_itself_is_allowed():
    cases = [case("at-cap", content="cap")]
    assert longest_ids.longest_case_ids(cases, lengths({"cap": 100}), cap=100, n=1) == ["at-cap"]


def test_fewer_than_n_returns_all_eligible():
    cases = [case("a", content="a"), case("b", content="b")]
    assert longest_ids.longest_case_ids(cases, lengths({"a": 4, "b": 2}), cap=100, n=8) == ["a", "b"]


def test_n_of_zero_and_no_eligible_case_return_nothing():
    cases = [case("a", content="a")]
    assert longest_ids.longest_case_ids(cases, lengths({"a": 4}), cap=100, n=0) == []
    assert longest_ids.longest_case_ids(cases, lengths({"a": 200}), cap=100, n=8) == []


def test_the_measure_is_called_with_the_one_message_user_prompt():
    prompts = []

    def measure(prompt):
        prompts.append(prompt)
        return 1

    longest_ids.longest_case_ids([case("a", content="the prompt")], measure, cap=10, n=1)
    assert prompts == [[{"role": "user", "content": "the prompt"}]]


def _write_cases(path, cases):
    path.write_text("".join(json.dumps(row) + "\n" for row in cases), encoding="utf-8")


def test_cli_writes_one_id_per_line_with_halos_measurer(tmp_path, monkeypatch):
    cases_path = tmp_path / "train.jsonl"
    _write_cases(cases_path, [case("a", content="aa"), case("b", content="bbbb"), case("v", "validation", "vvvvvv")])
    monkeypatch.setattr(longest_ids, "halo_measurer", lambda tokenizer: (lambda prompt, finals: (len(prompt[0]["content"]), [])))
    out = tmp_path / "ids" / "longest.txt"
    code = longest_ids.main(["--cases", str(cases_path), "--tokenizer", str(tmp_path / "tok"),
                             "--max-prompt-tokens", "100", "--n", "2", "--out", str(out)])
    assert code == 0
    assert out.read_text(encoding="utf-8") == "b\na\n"


def test_cli_refuses_to_overwrite_an_existing_list(tmp_path, monkeypatch):
    cases_path = tmp_path / "train.jsonl"
    _write_cases(cases_path, [case("a")])
    out = tmp_path / "ids.txt"
    out.write_text("kept\n", encoding="utf-8")
    called = []
    monkeypatch.setattr(longest_ids, "halo_measurer", lambda tokenizer: called.append(tokenizer))
    code = longest_ids.main(["--cases", str(cases_path), "--tokenizer", "tok",
                             "--max-prompt-tokens", "100", "--n", "1", "--out", str(out)])
    assert code == 2 and out.read_text(encoding="utf-8") == "kept\n" and called == []


def test_cli_exits_one_when_no_case_fits(tmp_path, monkeypatch):
    cases_path = tmp_path / "train.jsonl"
    _write_cases(cases_path, [case("a", content="long")])
    monkeypatch.setattr(longest_ids, "halo_measurer", lambda tokenizer: (lambda prompt, finals: (500, [])))
    out = tmp_path / "ids.txt"
    code = longest_ids.main(["--cases", str(cases_path), "--tokenizer", "tok",
                             "--max-prompt-tokens", "100", "--n", "8", "--out", str(out)])
    assert code == 1 and out.read_text(encoding="utf-8") == ""
