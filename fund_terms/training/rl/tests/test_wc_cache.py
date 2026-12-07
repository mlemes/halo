import pytest

import wc_cache as wc

CFG = "rewards: [p1, p2]"


def row(case_id, finals, rewards=None, lookup="r-1"):
    prompt = [{"role": "user", "content": case_id}, {"role": "tool", "content": lookup}]
    out = {"case_id": case_id, "prompt": prompt, "completions": [[{"role": "assistant", "content": f}] for f in finals]}
    if rewards is not None:
        out["rewards"] = rewards
    return out


def test_retry_scores_only_unresolved(tmp_path):
    path = tmp_path / "cache.jsonl"
    rows = [row("a", ["x", "y"]), row("b", ["x", "y"])]
    cache = wc.load_cache(path)
    assert len(wc.split_unresolved(rows, cache, CFG)) == 2
    # first pass: b came back unscored (outage), a resolved
    scored = [row("a", ["x", "y"], [1.0, 0.5]), row("b", ["x", "y"], None)]
    assert wc.absorb(path, scored, cache, CFG) == 1
    again = wc.load_cache(path)
    todo = wc.split_unresolved(rows, again, CFG)
    assert [r["case_id"] for r in todo] == ["b"]
    wc.absorb(path, [row("b", ["x", "y"], [0.0, 1.0])], again, CFG)
    final = wc.assemble(rows, again, CFG)
    assert [r["rewards"] for r in final] == [[1.0, 0.5], [0.0, 1.0]]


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
        wc.check_policy_config("policies: [POLICY_ID_INVENTED_CLAUSE]")
    wc.check_policy_config("rewards:\n- policies: [a, b, c]\n", 3)
    with pytest.raises(SystemExit):
        wc.check_policy_config("rewards:\n- policies: [a, b, c]\n", 1)
