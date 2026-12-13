"""Black-box tests for targeted_v6: balanced selection and rollout combination.

Synthetic data only: no network, GPU, private data or git.
"""

import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest

RL_DIR = Path(__file__).resolve().parents[1]
EVAL_DIR = RL_DIR.parents[1] / "eval"
RESULTS_DIR = RL_DIR.parents[1] / "results"
for _p in (str(RESULTS_DIR), str(EVAL_DIR), str(RL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import audited_rl  # noqa: E402
import signal_v6  # noqa: E402  (revision source)
import targeted_v6 as t  # noqa: E402

REVISION = signal_v6.REVISION
MODEL = "v6-sft"
COUNTRIES = ("BR", "US")
VERDICTS = ("approvable", "insufficient_information", "not_approvable")
CELLS = [(c, v) for c in COUNTRIES for v in VERDICTS]
PER_CELL = 32
BLOCK = 48
PROMISING_VERDICTS = ("not_approvable", "insufficient_information")


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _rank(case_id):
    return hashlib.sha256(("v6-targeted-1:" + case_id).encode("utf-8")).hexdigest()


def _case(country, verdict, index):
    return {
        "id": _sha(f"case:{country}:{verdict}:{index}"),
        "country": country,
        "split": "train",
        "messages": [
            {"role": "user", "content": f"prompt {country} {verdict} {index}"},
            {"role": "assistant", "content": json.dumps({"overall": verdict, "findings": []})},
        ],
    }


def make_cases():
    return [_case(c, v, i) for c, v in CELLS for i in range(PER_CELL)]


def cell_of(case):
    return case["country"], json.loads(case["messages"][1]["content"])["overall"]


def make_promising(cases):
    ids = set()
    for country in COUNTRIES:
        for verdict in PROMISING_VERDICTS:
            pool = sorted((c for c in cases if cell_of(c) == (country, verdict)), key=lambda c: c["id"])
            ids.update(c["id"] for c in pool[: (6 if verdict == "not_approvable" else 5)])
    assert len(ids) == 22
    return ids


def expected_selection(cases, promising):
    chosen = set()
    for cell in CELLS:
        pool = [c for c in cases if cell_of(c) == cell]
        keep = [c["id"] for c in pool if c["id"] in promising]
        rest = sorted((c["id"] for c in pool if c["id"] not in promising), key=_rank)
        chosen.update(keep)
        chosen.update(rest[: 16 - len(keep)])
    return chosen


def counts(rows):
    out = {cell: 0 for cell in CELLS}
    for r in rows:
        out[cell_of(r)] += 1
    return out


# ---------------------------------------------------------------- select


def test_select_returns_96_original_dicts():
    cases = make_cases()
    out = t.select(cases, make_promising(cases))
    assert isinstance(out, list) and len(out) == 96
    assert len({c["id"] for c in out}) == 96
    by_id = {c["id"]: c for c in cases}
    for c in out:
        assert c is by_id[c["id"]] or c == by_id[c["id"]]


def test_select_two_balanced_blocks_of_48():
    cases = make_cases()
    out = t.select(cases, make_promising(cases))
    for block in (out[:BLOCK], out[BLOCK:]):
        assert len(block) == BLOCK
        assert counts(block) == {cell: 8 for cell in CELLS}


def test_select_retains_all_promising():
    cases = make_cases()
    promising = make_promising(cases)
    assert promising <= {c["id"] for c in t.select(cases, promising)}


def test_select_fills_with_smallest_hash():
    cases = make_cases()
    promising = make_promising(cases)
    assert {c["id"] for c in t.select(cases, promising)} == expected_selection(cases, promising)


def test_select_per_cell_totals_sixteen():
    cases = make_cases()
    out = t.select(cases, make_promising(cases))
    assert counts(out) == {cell: 16 for cell in CELLS}


def test_select_stable_under_input_order():
    cases = make_cases()
    promising = make_promising(cases)
    base = t.select(cases, promising)
    rev = t.select(list(reversed(cases)), promising)
    shuffled = sorted(cases, key=lambda c: _sha(c["id"] + "x"))
    assert [c["id"] for c in rev] == [c["id"] for c in base]
    assert [c["id"] for c in t.select(shuffled, set(promising))] == [c["id"] for c in base]


def test_select_does_not_mutate_inputs():
    cases = make_cases()
    promising = make_promising(cases)
    snap, psnap = copy.deepcopy(cases), set(promising)
    t.select(cases, promising)
    assert cases == snap and promising == psnap


def test_select_no_promising_in_cell_uses_pure_hash_order():
    cases = make_cases()
    promising = make_promising(cases)
    out = t.select(cases, promising)
    approvable = [c["id"] for c in out if cell_of(c)[1] == "approvable"]
    for country in COUNTRIES:
        pool = sorted((c["id"] for c in cases if cell_of(c) == (country, "approvable")), key=_rank)
        assert {i for i in approvable if i in set(pool)} == set(pool[:16])


def test_select_duplicate_case_rejected():
    cases = make_cases()
    promising = make_promising(cases)
    with pytest.raises(ValueError):
        t.select(cases + [copy.deepcopy(cases[0])], promising)


def test_select_bad_split_rejected():
    cases = make_cases()
    promising = make_promising(cases)
    cases[5]["split"] = "val"
    with pytest.raises(ValueError):
        t.select(cases, promising)


def test_select_missing_promising_id_rejected():
    cases = make_cases()
    promising = make_promising(cases)
    promising.add(_sha("not-a-case"))
    with pytest.raises(ValueError):
        t.select(cases, promising)


def test_select_wrong_promising_count_rejected():
    cases = make_cases()
    promising = make_promising(cases)
    with pytest.raises(ValueError):
        t.select(cases, set(sorted(promising)[:-1]))


def test_select_approvable_promising_rejected():
    cases = make_cases()
    promising = make_promising(cases)
    drop = next(i for i in promising if cell_of(next(c for c in cases if c["id"] == i))[1] == "not_approvable")
    promising.discard(drop)
    promising.add(next(c["id"] for c in cases if cell_of(c) == ("BR", "approvable")))
    with pytest.raises(ValueError):
        t.select(cases, promising)


def test_select_wrong_cell_quota_rejected():
    cases = make_cases()
    promising = make_promising(cases)
    with pytest.raises(ValueError):
        t.select(cases[:-1], promising)  # short cell: 31 cases


def test_select_wrong_total_rejected():
    cases = make_cases()
    promising = make_promising(cases)
    extra = _case("BR", "approvable", 999)
    with pytest.raises(ValueError):
        t.select(cases + [extra], promising)


def test_select_promising_quota_imbalance_rejected():
    cases = make_cases()
    br = [c["id"] for c in cases if c["country"] == "BR" and cell_of(c)[1] != "approvable"]
    promising = set(sorted(br)[:22])  # 22 all BR: wrong country split
    with pytest.raises(ValueError):
        t.select(cases, promising)


# --------------------------------------------------------------- combine


def _usage(n=4):
    return [{"prompt_tokens": 1000, "completion_tokens": 200 + i} for i in range(n)]


def _row(seeds, case_id="a" * 64, text="x"):
    return {
        "case_id": case_id,
        "prompt": [{"role": "user", "content": "hello"}],
        "model": MODEL,
        "revision": REVISION,
        "seeds": list(seeds),
        "finish_reasons": ["stop"] * len(seeds),
        "completions": [f"{text}{s}" for s in seeds],
        "usage": _usage(len(seeds)),
    }


def pair():
    return _row(range(42, 46), text="a"), _row(range(46, 50), text="b")


def test_combine_merges_eight_samples_in_order():
    first, extra = pair()
    out = t.combine(first, extra)
    assert out["seeds"] == list(range(42, 50))
    assert out["completions"] == first["completions"] + extra["completions"]
    assert out["finish_reasons"] == ["stop"] * 8
    assert out["usage"] == first["usage"] + extra["usage"]
    assert out["case_id"] == first["case_id"]
    assert out["prompt"] == first["prompt"]
    assert out["model"] == MODEL and out["revision"] == REVISION


def test_combine_returns_new_row_and_preserves_inputs():
    first, extra = pair()
    f0, e0 = copy.deepcopy(first), copy.deepcopy(extra)
    out = t.combine(first, extra)
    assert out is not first and out is not extra
    assert first == f0 and extra == e0
    out["completions"].append("mutated")
    out["usage"].append(None)
    assert first == f0 and extra == e0


def test_combine_inputs_are_valid_rollouts_per_audited_rl():
    first, extra = pair()
    expected = {"case_id": first["case_id"], "prompt": first["prompt"]}
    assert audited_rl._validate_rollout(first, expected, MODEL, REVISION) == first["completions"]
    shifted = dict(extra, seeds=list(audited_rl.SEEDS))
    audited_rl._validate_rollout(shifted, expected, MODEL, REVISION)


def test_combine_accepts_null_usage_entries():
    first, extra = pair()
    first["usage"][1] = None
    out = t.combine(first, extra)
    assert out["usage"][1] is None and len(out["usage"]) == 8


def test_combine_swapped_order_refused():
    first, extra = pair()
    with pytest.raises(ValueError):
        t.combine(extra, first)


def test_combine_different_case_refused():
    first, extra = pair()
    extra["case_id"] = "b" * 64
    with pytest.raises(ValueError):
        t.combine(first, extra)


def test_combine_changed_prompt_refused():
    first, extra = pair()
    extra["prompt"] = [{"role": "user", "content": "different"}]
    with pytest.raises(ValueError):
        t.combine(first, extra)


@pytest.mark.parametrize(
    "seeds", [[42, 43, 44, 45], [46, 47, 48, 50], [46, 47, 49, 48], [47, 48, 49, 50], [46.0, 47, 48, 49]]
)
def test_combine_wrong_extra_seeds_refused(seeds):
    first, extra = pair()
    extra["seeds"] = seeds
    with pytest.raises(ValueError):
        t.combine(first, extra)


def test_combine_wrong_first_seeds_refused():
    first, extra = pair()
    first["seeds"] = [41, 42, 43, 44]
    with pytest.raises(ValueError):
        t.combine(first, extra)


@pytest.mark.parametrize("which", ["first", "extra"])
@pytest.mark.parametrize("bad", ["length", "content_filter", None])
def test_combine_truncation_refused(which, bad):
    first, extra = pair()
    target = first if which == "first" else extra
    target["finish_reasons"][2] = bad
    with pytest.raises(ValueError):
        t.combine(first, extra)


@pytest.mark.parametrize("which", ["first", "extra"])
def test_combine_wrong_model_refused(which):
    first, extra = pair()
    (first if which == "first" else extra)["model"] = "v6-base"
    with pytest.raises(ValueError):
        t.combine(first, extra)


@pytest.mark.parametrize("which", ["first", "extra"])
def test_combine_wrong_revision_refused(which):
    first, extra = pair()
    (first if which == "first" else extra)["revision"] = "0" * 40
    with pytest.raises(ValueError):
        t.combine(first, extra)


@pytest.mark.parametrize("field", ["completions", "finish_reasons", "usage"])
@pytest.mark.parametrize("n", [3, 5])
@pytest.mark.parametrize("which", ["first", "extra"])
def test_combine_invalid_count_refused(field, n, which):
    first, extra = pair()
    target = first if which == "first" else extra
    target[field] = (target[field] + target[field])[:n]
    with pytest.raises(ValueError):
        t.combine(first, extra)


def test_combine_non_string_completion_refused():
    first, extra = pair()
    extra["completions"][0] = 7
    with pytest.raises(ValueError):
        t.combine(first, extra)


@pytest.mark.parametrize(
    "field,value",
    [
        ("prompt_tokens", audited_rl.MAX_PROMPT_TOKENS + 1),
        ("completion_tokens", audited_rl.MAX_COMPLETION_TOKENS + 1),
        ("completion_tokens", -1),
        ("completion_tokens", 1.5),
        ("prompt_tokens", True),
    ],
)
@pytest.mark.parametrize("which", ["first", "extra"])
def test_combine_usage_beyond_cap_refused(field, value, which):
    first, extra = pair()
    (first if which == "first" else extra)["usage"][3][field] = value
    with pytest.raises(ValueError):
        t.combine(first, extra)


def test_combine_usage_at_cap_accepted():
    first, extra = pair()
    first["usage"][0] = {
        "prompt_tokens": audited_rl.MAX_PROMPT_TOKENS,
        "completion_tokens": audited_rl.MAX_COMPLETION_TOKENS,
    }
    assert len(t.combine(first, extra)["usage"]) == 8


@pytest.mark.parametrize("field", ["prompt_tokens", "completion_tokens"])
def test_reject_partial_token_metadata(field):
    first, extra = pair()
    first[field] = 20 if field == "prompt_tokens" else [1, 2, 3, 4]
    with pytest.raises(ValueError):
        t.combine(first, extra)


def test_reject_null_measured_size():
    first, extra = pair()
    first["completion_tokens"] = [1, None, 3, 4]
    extra["completion_tokens"] = [1, 2, 3, 4]
    with pytest.raises(ValueError):
        t.combine(first, extra)


@pytest.mark.parametrize("bad", [b"1234", bytearray(b"1234")])
def test_reject_binary_seed_sequence(bad):
    with pytest.raises(ValueError):
        audited_rl._validate_seeds(bad)
