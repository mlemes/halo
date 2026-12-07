from fteval.matching import match_findings


def test_bracketed_provision_ids_match_strictly():
    # The prompt shows IDs as [id]; a prediction that keeps the brackets cites the same provision.
    prompt = "rules [cvm175-pg-art40-inc3] text"
    gold = [{"type": "insufficient_information", "provision_ids": ["cvm175-pg-art40-inc3"]}]
    pred = [{"type": "insufficient_information", "provision_ids": [" [cvm175-pg-art40-inc3] "]}]
    assert match_findings(pred, gold, prompt)["strict"] == [(0, 0)]


def test_unknown_provision_still_fails_strict():
    prompt = "rules [cvm175-pg-art40-inc3] text"
    gold = [{"type": "insufficient_information", "provision_ids": ["cvm175-pg-art40-inc3"]}]
    pred = [{"type": "insufficient_information", "provision_ids": ["cvm175-pg-art40-inc3", "Art. 40"]}]
    assert match_findings(pred, gold, prompt)["strict"] == []
