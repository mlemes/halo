import json

import conftest


def test_fteval_matching_importable_from_eval_dir():
    from fteval import matching
    assert callable(matching.parse_answer) and callable(matching.match_findings)
    overall, valid, invalid = matching.parse_answer(conftest.good_final(conftest.make_case("a", "conflict")))
    assert overall == "not_approvable" and len(valid) == 1 and invalid == 0


def test_fixture_cases_have_expected_format(cases):
    train = [c for c in cases if c["split"] == "train"]
    assert len(train) == 13
    assert {c["split"] for c in cases} == {"train", "validation", "test_oot"}
    for c in cases:
        assert [m["role"] for m in c["messages"]] == ["user", "assistant"]
        json.loads(c["messages"][1]["content"])
        assert "[CONTEXTO REGULATÓRIO]" in c["messages"][0]["content"] or "[REGULATORY CONTEXT]" in c["messages"][0]["content"]
