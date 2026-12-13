# SPDX-License-Identifier: Apache-2.0
"""Black-box tests for measured_v6.select(cases, groups).

Synthetic data only: no network, GPU, secrets or git.
"""

import copy
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

import pytest

RL_DIR = Path(__file__).resolve().parents[1]
EVAL_DIR = RL_DIR.parents[1] / "eval"
RESULTS_DIR = RL_DIR.parents[1] / "results"
for _p in (str(RESULTS_DIR), str(EVAL_DIR), str(RL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import measured_v6 as m  # noqa: E402

COUNTRIES = ("BR", "US")
VERDICTS = ("approvable", "insufficient_information", "not_approvable")
CELLS = [(c, v) for c in COUNTRIES for v in VERDICTS]
NON_APPROVAL = [cell for cell in CELLS if cell[1] != "approvable"]
PER_CELL = 16
TOTAL = 96


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _case(country, verdict, index):
    return {
        "id": _sha(f"measured:{country}:{verdict}:{index}"),
        "split": "train",
        "country": country,
        "messages": [
            {"role": "user", "content": f"prompt {country} {verdict} {index}"},
            {"role": "assistant", "content": json.dumps({"overall": verdict, "findings": []})},
        ],
    }


def _group(case, changed, contrast):
    return {
        "case_id": case["id"],
        "country": case["country"],
        "verdict": json.loads(case["messages"][1]["content"])["overall"],
        "changed": changed,
        "contrast": contrast,
        "extra_field": "ignored",
    }


def build(spec):
    """spec: {cell: (measured, changed_only, other)}; approval cells must have measured == 0.

    Returns (cases, groups, tiers) where tiers maps id -> "measured" | "changed" | "other".
    """
    cases, groups, tiers = [], [], {}
    for cell, (n_measured, n_changed, n_other) in spec.items():
        country, verdict = cell
        flags = [("measured", True, True)] * n_measured
        flags += [("changed", True, False)] * n_changed
        flags += [("other", False, False)] * n_other
        for index, (tier, changed, contrast) in enumerate(flags):
            case = _case(country, verdict, index)
            cases.append(case)
            groups.append(_group(case, changed, contrast))
            tiers[case["id"]] = tier
    return cases, groups, tiers


def spec_default(measured=8, changed=3, other=20, approvable_changed=4, approvable_other=20):
    spec = {}
    for cell in CELLS:
        if cell[1] == "approvable":
            spec[cell] = (0, approvable_changed, approvable_other)
        else:
            spec[cell] = (measured, changed, other)
    return spec


def shuffled(cases, groups, seed):
    order = list(range(len(cases)))
    random.Random(seed).shuffle(order)
    return [cases[i] for i in order], [groups[i] for i in order]


def cell_of(case):
    return (case["country"], json.loads(case["messages"][1]["content"])["overall"])


def ids(result):
    return [case["id"] for case in result]


def run(spec=None):
    cases, groups, tiers = build(spec or spec_default())
    return m.select(cases, groups), cases, groups, tiers


# ---------------------------------------------------------------- shape


def test_returns_96_cases_16_per_cell():
    result, *_ = run()
    assert len(result) == TOTAL
    assert len(set(ids(result))) == TOTAL
    counts = Counter(cell_of(c) for c in result)
    assert set(counts) == set(CELLS)
    assert all(n == PER_CELL for n in counts.values())


def test_returns_original_case_records_from_input():
    result, cases, _, _ = run()
    by_id = {c["id"]: c for c in cases}
    for case in result:
        assert case == by_id[case["id"]]


def test_does_not_mutate_inputs():
    cases, groups, _ = build(spec_default())
    before = copy.deepcopy((cases, groups))
    m.select(cases, groups)
    assert (cases, groups) == before


def test_extra_group_keys_are_tolerated():
    result, *_ = run()
    assert len(result) == TOTAL


def test_exact_minimum_input_selects_everything():
    # 16 per cell exactly, 8 measured in each non-approval cell -> 16 per country.
    spec = {}
    for cell in CELLS:
        spec[cell] = (0, 8, 8) if cell[1] == "approvable" else (8, 4, 4)
    result, cases, *_ = run(spec)
    assert sorted(ids(result)) == sorted(c["id"] for c in cases)


def test_large_input_size_is_not_fixed():
    spec = spec_default(measured=40, changed=10, other=60, approvable_changed=30, approvable_other=60)
    result, *_ = run(spec)
    assert len(result) == TOTAL
    assert all(n == PER_CELL for n in Counter(cell_of(c) for c in result).values())


def test_uneven_cell_sizes_are_accepted():
    spec = spec_default()
    spec[("BR", "approvable")] = (0, 1, 50)
    spec[("US", "not_approvable")] = (9, 0, 100)
    result, *_ = run(spec)
    assert len(result) == TOTAL


# ---------------------------------------------------------------- priority


def test_prefers_measured_up_to_cell_capacity():
    spec = spec_default(measured=25, changed=5, other=5)
    result, _, _, tiers = run(spec)
    for cell in NON_APPROVAL:
        picked = [c for c in result if cell_of(c) == cell]
        assert [tiers[c["id"]] for c in picked] == ["measured"] * PER_CELL


def test_measured_then_changed_then_fill():
    # 5 measured, 4 changed-only, 30 other per non-approval cell.
    spec = spec_default(measured=5, changed=4, other=30)
    # keep >= 16 measured per country: add measured via a lopsided split.
    for country in COUNTRIES:
        spec[(country, "not_approvable")] = (11, 4, 30)
    result, _, _, tiers = run(spec)
    for country in COUNTRIES:
        picked = [c for c in result if cell_of(c) == (country, "insufficient_information")]
        counts = Counter(tiers[c["id"]] for c in picked)
        assert counts == {"measured": 5, "changed": 4, "other": 7}
        picked = [c for c in result if cell_of(c) == (country, "not_approvable")]
        counts = Counter(tiers[c["id"]] for c in picked)
        assert counts == {"measured": 11, "changed": 4, "other": 1}


def test_changed_groups_are_prioritised_over_unchanged_in_approvable_cells():
    spec = spec_default(approvable_changed=10, approvable_other=40)
    result, _, _, tiers = run(spec)
    for country in COUNTRIES:
        picked = [c for c in result if cell_of(c) == (country, "approvable")]
        counts = Counter(tiers[c["id"]] for c in picked)
        assert counts == {"changed": 10, "other": 6}


def test_changed_overflow_selects_only_changed():
    spec = spec_default(measured=8, changed=30, other=30, approvable_changed=30)
    result, _, _, tiers = run(spec)
    for cell in NON_APPROVAL:
        picked = [c for c in result if cell_of(c) == cell]
        assert Counter(tiers[c["id"]] for c in picked) == {"measured": 8, "changed": 8}
    for country in COUNTRIES:
        picked = [c for c in result if cell_of(c) == (country, "approvable")]
        assert {tiers[c["id"]] for c in picked} == {"changed"}


def test_measured_in_one_cell_can_satisfy_country_minimum():
    spec = spec_default(measured=0, changed=5, other=30)
    for country in COUNTRIES:
        spec[(country, "not_approvable")] = (20, 5, 30)
    result, _, _, tiers = run(spec)
    for country in COUNTRIES:
        picked = [c for c in result if cell_of(c) == (country, "not_approvable")]
        assert {tiers[c["id"]] for c in picked} == {"measured"}
        measured = [c for c in result if c["country"] == country and tiers[c["id"]] == "measured"]
        assert len(measured) == PER_CELL


# ---------------------------------------------------------------- determinism


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_selection_independent_of_input_permutation(seed):
    spec = spec_default(measured=25, changed=10, other=30, approvable_changed=30)
    cases, groups, _ = build(spec)
    base = m.select(cases, groups)
    cases2, groups2 = shuffled(cases, groups, seed)
    other = m.select(cases2, groups2)
    assert sorted(ids(base)) == sorted(ids(other))


def test_repeated_calls_are_identical():
    cases, groups, _ = build(spec_default(measured=25, changed=10, other=30))
    first = m.select(cases, groups)
    second = m.select(cases, groups)
    assert ids(first) == ids(second)


def test_fill_tier_ties_independent_of_permutation():
    spec = spec_default(measured=8, changed=0, other=50, approvable_changed=0, approvable_other=50)
    cases, groups, _ = build(spec)
    base = sorted(ids(m.select(cases, groups)))
    for seed in (11, 12, 13):
        cases2, groups2 = shuffled(cases, groups, seed)
        assert sorted(ids(m.select(cases2, groups2))) == base


def test_selection_depends_on_ids_not_message_text():
    cases, groups, _ = build(spec_default(measured=25, changed=10, other=30))
    base = sorted(ids(m.select(cases, groups)))
    edited = copy.deepcopy(cases)
    for case in edited:
        case["messages"][0]["content"] += " (edited)"
    assert sorted(ids(m.select(edited, groups))) == base


# ---------------------------------------------------------------- validation


def _expect_error(cases, groups):
    with pytest.raises(ValueError):
        m.select(cases, groups)


def test_group_list_too_short():
    cases, groups, _ = build(spec_default())
    _expect_error(cases, groups[:-1])


def test_group_list_too_long():
    cases, groups, _ = build(spec_default())
    _expect_error(cases, groups + [copy.deepcopy(groups[0])])


def test_swapped_groups_misaligned():
    cases, groups, _ = build(spec_default())
    groups[0], groups[1] = groups[1], groups[0]
    _expect_error(cases, groups)


def test_group_case_id_differs():
    cases, groups, _ = build(spec_default())
    groups[5]["case_id"] = _sha("unknown")
    _expect_error(cases, groups)


def test_group_country_mismatch():
    cases, groups, _ = build(spec_default())
    groups[0]["country"] = "US" if groups[0]["country"] == "BR" else "BR"
    _expect_error(cases, groups)


def test_group_verdict_mismatch():
    cases, groups, _ = build(spec_default())
    i = next(i for i, g in enumerate(groups) if g["verdict"] == "not_approvable")
    groups[i]["verdict"] = "insufficient_information"
    _expect_error(cases, groups)


@pytest.mark.parametrize("key", ["case_id", "country", "verdict", "changed", "contrast"])
def test_group_missing_required_key(key):
    cases, groups, _ = build(spec_default())
    del groups[3][key]
    _expect_error(cases, groups)


def test_duplicate_case_id_with_matching_duplicate_group():
    cases, groups, _ = build(spec_default())
    cases.append(copy.deepcopy(cases[0]))
    groups.append(copy.deepcopy(groups[0]))
    _expect_error(cases, groups)


def test_duplicate_case_id_between_different_cases():
    cases, groups, _ = build(spec_default())
    cases[1]["id"] = cases[0]["id"]
    groups[1]["case_id"] = groups[0]["case_id"]
    _expect_error(cases, groups)


@pytest.mark.parametrize("split", ["val", "test", "", None])
def test_nontrain_split_rejected(split):
    cases, groups, _ = build(spec_default())
    cases[2]["split"] = split
    _expect_error(cases, groups)


def test_missing_split_rejected():
    cases, groups, _ = build(spec_default())
    del cases[2]["split"]
    _expect_error(cases, groups)


@pytest.mark.parametrize("bad", [1, 0, "true", None, 1.0])
@pytest.mark.parametrize("field", ["changed", "contrast"])
def test_non_boolean_flags_rejected(field, bad):
    cases, groups, _ = build(spec_default())
    i = next(i for i, g in enumerate(groups) if g["verdict"] != "approvable")
    groups[i][field] = bad
    _expect_error(cases, groups)


def test_contrast_without_change_is_inconsistent():
    cases, groups, _ = build(spec_default(measured=12))
    i = next(i for i, g in enumerate(groups) if g["contrast"])
    groups[i]["changed"] = False
    _expect_error(cases, groups)


@pytest.mark.parametrize("changed", [True, False])
def test_approval_contrast_rejected(changed):
    cases, groups, _ = build(spec_default())
    i = next(i for i, g in enumerate(groups) if g["verdict"] == "approvable")
    groups[i]["changed"] = changed
    groups[i]["contrast"] = True
    _expect_error(cases, groups)


def test_approval_contrast_rejected_even_if_unselected():
    cases, groups, _ = build(spec_default(approvable_changed=0, approvable_other=60))
    i = next(i for i, g in enumerate(groups) if g["verdict"] == "approvable")
    groups[i]["changed"] = True
    groups[i]["contrast"] = True
    _expect_error(cases, groups)


@pytest.mark.parametrize("country", COUNTRIES)
def test_fewer_than_16_measured_in_a_country(country):
    spec = spec_default()
    spec[(country, "insufficient_information")] = (8, 3, 20)
    spec[(country, "not_approvable")] = (7, 4, 20)
    cases, groups, _ = build(spec)
    _expect_error(cases, groups)


def test_measured_counted_after_selection_not_before():
    # 100 measured available in one BR cell, but only 16 fit there; other BR cell has none:
    # exactly 16 measured selected, which is allowed.
    spec = spec_default(measured=0, changed=5, other=30)
    spec[("BR", "not_approvable")] = (100, 0, 0)
    spec[("US", "not_approvable")] = (16, 0, 5)
    result, _, _, tiers = run(spec)
    assert len([c for c in result if c["country"] == "BR" and tiers[c["id"]] == "measured"]) == PER_CELL


@pytest.mark.parametrize("cell", CELLS)
def test_underfilled_cell_rejected(cell):
    spec = spec_default(measured=10, changed=3, other=20)
    spec[cell] = (0, 8, 7) if cell[1] == "approvable" else (10, 2, 3)
    cases, groups, _ = build(spec)
    _expect_error(cases, groups)


def test_missing_cell_rejected():
    spec = spec_default()
    del spec[("US", "approvable")]
    cases, groups, _ = build(spec)
    _expect_error(cases, groups)


def test_empty_inputs_rejected():
    _expect_error([], [])


def test_unknown_country_rejected():
    cases, groups, _ = build(spec_default())
    cases[0]["country"] = "FR"
    groups[0]["country"] = "FR"
    _expect_error(cases, groups)


def test_unknown_verdict_rejected():
    cases, groups, _ = build(spec_default())
    cases[0]["messages"][1]["content"] = json.dumps({"overall": "maybe"})
    groups[0]["verdict"] = "maybe"
    _expect_error(cases, groups)


@pytest.mark.parametrize("content", ["not json", "{}", "[]", json.dumps({"overall": 3})])
def test_invalid_reference_verdict_rejected(content):
    cases, groups, _ = build(spec_default())
    cases[0]["messages"][1]["content"] = content
    _expect_error(cases, groups)


def test_missing_assistant_message_rejected():
    cases, groups, _ = build(spec_default())
    cases[0]["messages"] = cases[0]["messages"][:1]
    _expect_error(cases, groups)


@pytest.mark.parametrize("bad_id", ["", "  ", None, 7])
def test_invalid_case_id_rejected(bad_id):
    cases, groups, _ = build(spec_default())
    cases[0]["id"] = bad_id
    groups[0]["case_id"] = bad_id
    _expect_error(cases, groups)


def test_non_dict_records_rejected():
    cases, groups, _ = build(spec_default())
    _expect_error(cases[:-1] + ["not a case"], groups)
    _expect_error(cases, groups[:-1] + [None])


def test_score_rewards_only_valid_correct_verdicts():
    import targeted_score as score  # noqa: PLC0415

    assert score.measured_reward({"correct": False, "reward": 0.0}) == 0.0
    assert score.measured_reward({"correct": True, "reward": 0.0}) == 0.2
    assert score.measured_reward({"correct": True, "reward": 0.5}) == pytest.approx(0.6)
    assert score.measured_reward({"correct": True, "reward": 1.0}) == 1.0


def test_only_different_answers_with_different_policy_outcomes_count():
    import targeted_guard as guard  # noqa: PLC0415

    a = [0.2, 0.2] + [0.0] * 6
    b = [0.2, 0.0] + [0.0] * 6
    ok = [True, True] + [False] * 6
    answers = ['{"a":1}', '{"a": 1}'] + ["wrong"] * 6
    assert guard.effect(a, b, ok, answers, direct=True) == (True, False)
    answers[1] = '{"a":2}'
    assert guard.effect(a, b, ok, answers, direct=True) == (True, True)
    assert guard.effect(a, b, [False] + ok[1:], answers, direct=True) == (True, False)
    assert guard.effect(a, a, ok, answers, direct=True) == (False, False)


def test_screen_rejects_changed_train_file(tmp_path):
    import measured_screen as screen  # noqa: PLC0415

    train = tmp_path / "train.jsonl"
    train.write_text("{}\n")
    with pytest.raises(ValueError, match="train"):
        screen.expanded(train)
