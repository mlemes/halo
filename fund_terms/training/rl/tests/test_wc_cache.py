from pathlib import Path

import pytest

import wc_cache as wc

CFG = "rewards: [p1, p2]"
FILLED = """\
# example: --environment-id <ENVIRONMENT_ID> and POLICY_ID_X appear in this comment only
rewards:
  - source: whitecircle
    environment_id: env_8f3a
    policies: [pol_1, pol_2, pol_3]
"""


def row(case_id, finals, rewards=None, lookup="r-1", **extra):
    prompt = [{"role": "user", "content": case_id}, {"role": "tool", "content": lookup}]
    out = {"case_id": case_id, "prompt": prompt, "completions": [[{"role": "assistant", "content": f}] for f in finals]}
    if rewards is not None:
        out["rewards"] = rewards
    return {**out, **extra}


def test_retry_scores_only_unresolved(tmp_path):
    path = tmp_path / "cache.jsonl"
    rows = [row("a", ["x", "y"]), row("b", ["x", "y"])]
    cache = wc.load_cache(path)
    assert len(wc.split_unresolved(rows, cache, CFG)) == 2
    # first pass: b came back unscored (outage), a resolved
    scored = [row("a", ["x", "y"], [1.0, 0.5]), row("b", ["x", "y"], None)]
    assert wc.absorb(path, scored, cache, CFG) == 2
    again = wc.load_cache(path)
    todo = wc.split_unresolved(rows, again, CFG)
    assert [r["case_id"] for r in todo] == ["b"]
    wc.absorb(path, [row("b", ["x", "y"], [0.0, 1.0])], again, CFG)
    final = wc.assemble(rows, again, CFG)
    assert [r["rewards"] for r in final] == [[1.0, 0.5], [0.0, 1.0]]


def test_partial_scorer_output_is_kept_and_combined_with_a_retry(tmp_path):
    """Halo drops a completion it could not score: the row comes back shorter. Its priced completions are kept and
    the retry sends only the rest, then the two attempts assemble into one full row."""
    path = tmp_path / "cache.jsonl"
    full = row("a", ["w", "x", "y", "z"])
    cache = {}
    first = row("a", ["w", "y"], [1.0, 0.0], flags=[["f1"], []])  # x and z were dropped
    assert wc.absorb(path, [first], cache, CFG) == 2
    assert wc.assemble([full], cache, CFG) == []  # not complete yet
    todo = wc.split_unresolved([full], cache, CFG)
    assert [c[0]["content"] for c in todo[0]["completions"]] == ["x", "z"] and todo[0]["case_id"] == "a"
    wc.absorb(path, [row("a", ["x", "z"], [0.5, 1.0], flags=[[], ["f2"]])], cache, CFG)
    (done,) = wc.assemble([full], cache, CFG)
    assert done["rewards"] == [1.0, 0.5, 0.0, 1.0] and len(done["completions"]) == 4
    reloaded = wc.load_cache(path)
    assert reloaded == cache
    key = wc.completion_key(full["prompt"], full["completions"][0], CFG)
    assert reloaded[key]["extra"] == {"flags": ["f1"]}  # what the scorer wrote beside the reward is kept


def test_other_policy_config_never_reuses_scores(tmp_path):
    path = tmp_path / "cache.jsonl"
    cache = wc.load_cache(path)
    wc.absorb(path, [row("a", ["x"], [1.0])], cache, CFG)
    assert wc.split_unresolved([row("a", ["x"])], cache, "rewards: [p1]") != []


def test_same_case_other_lookup_history_is_a_different_key(tmp_path):
    cache = {}
    wc.absorb(tmp_path / "c.jsonl", [row("a", ["x"], [1.0], lookup="r-1")], cache, CFG)
    assert wc.split_unresolved([row("a", ["x"], lookup="r-2")], cache, CFG)


def test_bad_rewards_not_cached(tmp_path):
    cache = {}
    assert wc.absorb(tmp_path / "c.jsonl", [row("a", ["x"], [2.0]), row("b", ["x"], [])], cache, CFG) == 0


def test_placeholder_config_refused():
    with pytest.raises(SystemExit):
        wc.check_policy_config(
            "rewards:\n- environment_id: ENVIRONMENT_ID_PLACEHOLDER\n  policies: [POLICY_ID_INVENTED_CLAUSE]\n"
        )
    with pytest.raises(SystemExit):
        wc.check_policy_config("rewards:\n- environment_id: e1\n  policies: [POLICY_ID_INVENTED_CLAUSE]\n")
    with pytest.raises(SystemExit):
        wc.check_policy_config("rewards:\n- policies: [a]\n")  # no environment id


def test_filled_config_with_placeholder_comments_passes():
    wc.check_policy_config(FILLED, 3, active_policies=3)


def test_shipped_template_is_refused_until_filled():
    template = (Path(__file__).resolve().parents[1] / "config" / "score_wc.yaml").read_text(encoding="utf-8")
    with pytest.raises(SystemExit):
        wc.check_policy_config(template, 3, active_policies=3)
    filled = template.replace("ENVIRONMENT_ID_PLACEHOLDER", "env_8f3a").replace(
        "[POLICY_ID_INVENTED_CLAUSE, POLICY_ID_LOOKUP_MISS, POLICY_ID_UNRESOLVED_FACT]", "[p1, p2, p3]"
    )
    wc.check_policy_config(filled, 3, active_policies=3)


def test_policy_count_and_active_confirmation():
    with pytest.raises(SystemExit, match="lists 3 policies, expected 1"):
        wc.check_policy_config(FILLED, 1, active_policies=1)
    with pytest.raises(SystemExit, match="confirmed active"):
        wc.check_policy_config(FILLED, 3)  # no operator confirmation of the server side
    with pytest.raises(SystemExit, match="confirmed active"):
        wc.check_policy_config(FILLED, 3, active_policies=1)
