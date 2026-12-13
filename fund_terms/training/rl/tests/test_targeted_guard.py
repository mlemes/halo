# SPDX-License-Identifier: Apache-2.0
"""Regression checks for the 96 x 8 release. No live scoring or training."""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import targeted_guard as guard  # noqa: E402


def test_twelve_updates_no_pilot_and_identical_arm_settings():
    a, b = guard.configs("checkpoint", "data", "out")
    for spec in (a, b):
        assert spec["save_steps"] == 12 and spec["test_size"] is None
        assert not spec["drop_degenerate_groups"] and not spec["dataloader_drop_last"]
        assert spec["per_device_train_batch_size"] * spec["gradient_accumulation_steps"] * 8 * 12 == 768
        assert spec["logging_steps"] == 1
    assert {k for k in a if a[k] != b[k]} == {"run_name", "output_dir", "dataset"}


def test_comparisons_require_distinct_correct_answers_and_positive_shift():
    control = [1.0, 1.0] + [0.0] * 6
    treatment = [1.0, 0.8] + [0.0] * 6
    correct = [True, True] + [False] * 6
    answers = ["one", "two"] + ["wrong"] * 6
    assert guard.effect(control, treatment, correct, answers) == (True, True)
    assert guard.effect(control, treatment, correct, ["same"] * 8) == (True, False)
    assert guard.effect(control, treatment, [True] + [False] * 7, answers) == (True, False)
    assert guard.effect(control, control, correct, answers) == (False, False)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -0.1, 1.2, True, 0.9])
def test_refuse_impossible_rewards(bad):
    with pytest.raises(ValueError):
        guard.effect([1.0] * 8, [bad] + [1.0] * 7, [True] * 8, ["a"] * 8)


def test_nonfinite_early_stop_only_for_numeric_metrics():
    assert guard.unstable("{'loss': nan, 'step': 1}")
    assert guard.unstable('{"grad_norm": Infinity}')
    assert not guard.unstable("Running with logging_nan_inf_filter=False")
    assert not guard.unstable("{'loss': -1.34e-07, 'grad_norm': 0.0}")


def test_observe_training_exit_and_metric_failure(tmp_path):
    import subprocess  # noqa: PLC0415

    with pytest.raises(RuntimeError, match="non-finite"):
        guard.monitored_train([sys.executable, "-c", "print({'loss': float('nan')})"], cwd=tmp_path, env={})
    with pytest.raises(subprocess.CalledProcessError):
        guard.monitored_train([sys.executable, "-c", "raise SystemExit(1)"], cwd=tmp_path, env={})


def test_receipts_require_both_decisions_and_aggregate():
    from targeted_score import decisions  # noqa: PLC0415

    keys = ("any", "q", "c")
    data = {"key": "abc", "score": 0.5, "metrics": {"any": 1.0, "q": 0.0, "c": 1.0}}
    assert decisions(data, "abc", keys) == {"unhelpful": False, "contradicted": True}
    for mutation in (
        {"score": 1.0},
        {"key": "changed"},
        {"metrics": {"any": 0, "q": 0, "c": 1}},
        {"metrics": {"any": 1, "q": 1}},
    ):
        with pytest.raises(ValueError):
            decisions(data | mutation, "abc", keys)


def test_policy_applies_once_and_never_below_zero():
    from targeted_score import pair_rewards  # noqa: PLC0415

    flags = {"unhelpful": True, "contradicted": True}
    assert pair_rewards([{"reward": 1}, {"reward": 0.1}], [flags, flags]) == ([1, 0.1], [0.8, 0.0])
    with pytest.raises(ValueError):
        pair_rewards([{"reward": 1}], [None])
    assert pair_rewards([{"reward": 0}], [None]) == ([0], [0])


def test_targeted_release_uses_both_country_minima_and_bound_files(tmp_path, monkeypatch):
    import json  # noqa: PLC0415

    import build_groups  # noqa: PLC0415

    directory = tmp_path / "release"
    directory.mkdir()
    pin = tmp_path / "pin.json"
    monkeypatch.setattr(guard, "RELEASE", pin)
    for arm in ("a", "b"):
        (directory / f"arm_{arm}.jsonl").write_text(arm)
    report = {
        "train_sha256": guard.audited_rl.TRAIN_SHA256,
        "pool_sha256": guard.audited_rl.POOL_SHA256,
        "export_digest": "a" * 64,
        "sampler_sha256": "b" * 64,
        "rollouts_sha256": "c" * 64,
        "kept": 96,
        "verified": True,
        "recipe": guard.RECIPE,
        "group_size": 8,
        "seeds": list(guard.SEEDS),
        "contrasts": {"BR": 16, "US": 16},
    }

    def repin():
        report["generation"] = build_groups._generation_id(
            directory / "arm_a.jsonl", directory / "arm_b.jsonl", report
        )
        (directory / "report.json").write_text(json.dumps(report))
        pin.write_text(json.dumps(guard.authorization(report)))

    def check(pilot=False):
        return guard.launch_specs(report, directory, report["generation"], pilot, "model", "out")

    repin()
    assert set(check()) == {"a", "b"}
    with pytest.raises(SystemExit):
        check(True)
    for country in ("BR", "US"):
        report["contrasts"][country] = 15
        repin()
        with pytest.raises(SystemExit, match="16"):
            check()
        report["contrasts"][country] = 16
    repin()
    pin.write_text("{}")
    with pytest.raises(SystemExit):
        check()
    repin()
    (directory / "arm_b.jsonl").write_text("swapped")
    with pytest.raises(ValueError):
        check()


def test_offline_receipts_are_verified_without_a_live_api_key(tmp_path, monkeypatch):
    import asyncio  # noqa: PLC0415

    import targeted_score as ts  # noqa: PLC0415

    from halo.rewards.terms import metric_key  # noqa: PLC0415

    monkeypatch.delenv("WHITECIRCLE_API_KEY", raising=False)
    term = ts.WhiteCircleTerm(
        environment_id="isolated", policies=("one", "two"), view=ts.View.FULL, name="redesign_review"
    )
    identity = {"policies": {"unhelpful": "one", "contradicted": "two"}}
    rows = [{"prompt": [{"role": "user", "content": "task"}], "completions": ["answer", "answer"]}]
    monkeypatch.setattr(ts.audited_wc, "evidence_packets", lambda p, a: [[p]])
    packets, _ = ts.requests(rows, identity)
    (key,) = packets
    metrics = {metric_key(term, k): v for k, v in zip(("flagged", "one", "two"), (1.0, 0.0, 1.0), strict=True)}
    ts.rl._write_jsonl(tmp_path / (key + ".json"), [{"key": key, "score": 0.5, "metrics": metrics}])
    flags, count = asyncio.run(ts.policy_scores(rows, identity, term, tmp_path))
    assert count == 1
    assert flags == [[{"unhelpful": False, "contradicted": True}] * 2]


@pytest.mark.parametrize(
    "metric", ["positive/kl_mean", "negative/kl_max", "negative/ref_logps_std", "positive/pg_objective_min"]
)
def test_distribution_metrics(metric):
    assert guard.unstable(f"{metric}: nan")
    assert guard.unstable(f"'{metric}': -inf")
    assert not guard.unstable(f"{metric}: 1e-09")


def test_visible_evidence_is_checked_against_the_clean_filing():
    import json  # noqa: PLC0415

    import targeted_score as ts  # noqa: PLC0415
    import visible_ids  # noqa: PLC0415

    text = "The notice period is 30 calendar days."
    original = (
        "Review.\n[REGULATORY CONTEXT]\n[r-1] rule.\n[DOCUMENT]\n"
        + text
        + "\n"
        + "A" * 860
        + "\nAnother section.\nReview date: 2026-01-01"
    )
    marked, parts = visible_ids.mark(original, "US")
    assert len(parts) == 2
    ref = {
        "type": "internal_inconsistency",
        "clause_id": "alias",
        "document_evidence_ids": ["hidden"],
        "provision_ids": [],
        "edit": {"current_span": text, "replacement_span": "The notice period is 60 days."},
        "question": None,
        "explanation": "Inconsistent.",
    }
    gold = {"overall": "not_approvable", "findings": [ref]}

    def answer(key):
        return json.dumps(dict(gold, findings=[dict(ref, clause_id=key, document_evidence_ids=[key])]))

    case = {
        "id": "example",
        "country": "US",
        "messages": [{"role": "user", "content": original}, {"role": "assistant", "content": json.dumps(gold)}],
    }
    row = {
        "prompt": [{"role": "user", "content": marked}],
        "case_id": "example",
        "prompt_tokens": 100,
        "completion_tokens": [10] * 8,
        "completions": [answer("doc-0001"), answer("doc-0002"), answer("doc-9999"), answer("alias")]
        + ["malformed"] * 4,
    }
    yes = {"unhelpful": False, "contradicted": True}
    no = {"unhelpful": False, "contradicted": False}
    (a, b), report = ts.build([case], [row], [[yes] + [no] * 7], {"example"})
    assert a[0]["rewards"][0] > 0
    assert a[0]["rewards"][1:] == [0.0] * 7
    assert b[0]["rewards"] == [0.0] * 8
    assert report["contrasts"]["US"] == 1
