from fteval.matching import match_findings, parse_answer, span_sim


def test_parse_think_fence_and_invalid_findings():
    overall, findings, invalid = parse_answer('<think>hmm</think>```json\n{"overall":"approvable","findings":[{"type":"bad"}]}\n```')
    assert overall == "approvable" and findings == [] and invalid == 1


def test_span_and_strict_match():
    g = {"type":"conflict", "provision_ids":["x"], "edit":{"current_span":"The fund may invest in stocks."}}
    p = {"type":"conflict", "provision_ids":["x"], "edit":{"current_span":"fund may invest in stocks"}}
    assert span_sim(g["edit"]["current_span"],p["edit"]["current_span"]) == 1
    assert len(match_findings([p],[g],"[x]")["strict"]) == 1


def test_findings_without_provisions_match_each_other_strictly():
    # Internal contradictions cite no provision; gold must match itself strictly.
    from fteval.matching import match_findings
    conflict = {"type": "conflict", "provision_ids": [], "edit": {"current_span": "o prazo de resgate é de 30 dias", "replacement_span": "x"}}
    missing = {"type": "insufficient_information", "provision_ids": [], "edit": None, "question": "Qual é o prazo?"}
    out = match_findings([conflict, missing], [conflict, missing], "prompt without ids")
    assert sorted(out["strict"]) == [(0, 0), (1, 1)]
    cited = dict(missing, provision_ids=["cvm175-pg-art40"])
    assert match_findings([cited], [missing], "[cvm175-pg-art40]")["lenient"] == []
