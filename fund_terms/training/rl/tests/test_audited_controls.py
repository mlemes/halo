"""Checks for packet construction, scoring integrity and the actual offline sampler."""

import json
from types import SimpleNamespace

import audited_preflight as pre
import audited_wc as wc
import pytest


def test_preserve_document_and_cited_rules():
    text = (
        "[REGULATORY CONTEXT]\n[R-A] original rule\n[R-B] "
        + "unused " * 31000
        + "\n[DOCUMENT]\n"
        + "ç" * 105000
        + "end of document"
    )
    parts = wc.packets(text, json.dumps({"findings": [{"provision_ids": ["R-A"]}]}))
    assert len(parts) > 1 and all(len(p.encode()) < 200000 for p in parts)
    full = "".join(parts)
    assert "original rule" in full and "unused" not in full
    assert "ç" * 105000 + "end of document" in full


def test_malformed_answer_does_not_hide_context():
    assert wc.packets("short", " ") == []
    assert wc.packets("short", "{") == ["short"]


def test_flags_require_all_three_and_consistent_scalar():
    keys = ("any", "v", "i", "u")
    good = SimpleNamespace(score=2 / 3, metrics={"any": 1, "v": 0, "i": 1, "u": 0}, error=None)
    assert wc.read_flags(good, keys) == {"vague": False, "irrelevant": True, "unsupported": False}
    for bad in [{"any": 1, "v": 0, "i": 1}, {"any": 0, "v": 0, "i": 0, "u": 0}, {"any": 1, "v": 2, "i": 0, "u": 0}]:
        with pytest.raises(ValueError):
            wc.read_flags(SimpleNamespace(score=2 / 3, metrics=bad, error=None), keys)


def test_equally_shifted_rewards_do_not_provide_a_contrast():
    assert pre.contrast([1, 1, -1, -1], [1, 1, -1, -1], [True] * 4) is None
    assert pre.contrast([0] * 4, [1, -1, 0, 0], [True, False, False, False]) is None
    assert pre.contrast([0] * 4, [1, -1, 0, 0], [True] * 4) == (0, 1, 2)


def test_configs_match_except_paths():
    a, b = pre.configs("checkpoint", "/data/release", "/runs", 48)
    assert a["drop_degenerate_groups"] is False and a["seed"] == 42
    assert a["loss_type"] == "grpo" and a["kl_beta"] == 0.04
    assert {k for k in a if a[k] != b[k]} == {"dataset", "output_dir", "run_name"}
    assert "v2-export" not in str(a)


def test_blind_review_ties_and_minimum_country_wins():
    rows = [{"id": str(i), "country": "BR" if i < 16 else "US"} for i in range(32)]
    expected = {r["id"]: 0 for r in rows}
    votes = {str(i): -1 if i < 6 else 0 for i in range(32)}
    assert not pre.review_passed(rows, expected, votes)
    votes["5"] = 0
    assert pre.review_passed(rows, expected, votes)
    votes.update({str(i): 1 for i in range(16, 20)})
    assert not pre.review_passed(rows, expected, votes)


def test_real_halo_sampler_has_the_same_order():
    a, b = pre.configs("checkpoint", "/data/release", "/runs", 48)
    ids = [i // 4 for i in range(192)]
    samples = list(range(192))
    assert pre.sampler_digest(ids, samples, a) == pre.sampler_digest(ids, samples, b)
    assert pre.sampler_digest(ids, samples, a) != pre.sampler_digest(ids, samples, {**b, "seed": 19})


def test_memory_coverage_requires_same_export_full_width_and_reloaded_saves():
    pilot = {"export_digest": "a", "groups": [{"prompt_tokens": 100, "completion_tokens": [1, 2, 3, 4]}]}
    assert pre.memory_covered(pilot, pilot, {"a": True, "b": True})
    assert not pre.memory_covered(pilot, pilot, {"a": True, "b": False})
    assert not pre.memory_covered(pilot, {**pilot, "export_digest": "b"}, {"a": True, "b": True})
    longer = {**pilot, "groups": [{"prompt_tokens": 101, "completion_tokens": [1] * 4}]}
    assert not pre.memory_covered(pilot, longer, {"a": True, "b": True})


def test_pilot_uses_the_longest_whole_block_independent_of_rewards():
    groups = [{"prompt_tokens": 50, "scores": [10]} for _ in range(192)]
    groups[111] = {"prompt_tokens": 80, "scores": [0]}
    assert pre.pilot_block(groups) == slice(96, 144)


def test_policy_union_includes_second_packet():
    assert wc.combined(
        [dict.fromkeys(wc.POLICIES, False), {"vague": False, "irrelevant": True, "unsupported": False}]
    )["irrelevant"]


def test_second_packet_keeps_full_filing_and_distinct_evidence():
    prompt = "[REGULATORY CONTEXT]\n[one] rule 1\n[two] rule 2\n[DOCUMENT]\n" + "text " * 7500
    parts = wc.evidence_packets(
        prompt, json.dumps({"findings": [{"provision_ids": ["one"]}, {"provision_ids": ["two"]}]})
    )
    assert len(parts) == 2 and "rule 2" in "".join(parts[1]) and "rule 1" in "".join(parts[0])
    assert all("text " * 7500 in "".join(messages) for messages in parts)


def test_uncited_internal_conflict_retains_filing_without_rule_dump():
    prompt = "[REGULATORY CONTEXT]\n[R-A] " + "unused " * 5000 + "\n[DOCUMENT]\nTerms A and B"
    answer = json.dumps({"findings": [{"type": "internal_inconsistency", "provision_ids": []}]})
    compact = "".join(wc.packets(prompt, answer))
    assert "Terms A and B" in compact and "unused" not in compact
    assert "unused" in "".join(wc.packets(prompt, "{"))
