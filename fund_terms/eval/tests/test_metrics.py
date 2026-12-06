from fteval.metrics import bootstrap, calculate


def row(gold=0,pred=0,matched=0):
    return {"gold":gold,"pred":pred,"matched_strict":matched,"matched_lenient":matched,"gold_overall":"approvable","overall":"approvable","parsed":True,"invalid_findings":0,"error":False,"provision_occurrences":0,"provision_exists":0,"gold_type_conflict":0,"gold_type_insufficient_information":0,"matched_type_conflict":0,"matched_type_insufficient_information":0,"edit_ratios":[]}


def test_empty_finding_metrics_and_rates():
    m=calculate([row()])
    assert m["finding_f1_strict"] == 1 and m["finding_precision_strict"] == 1 and m["clean_case_false_alarm_rate"] == 0


def test_bootstrap_deterministic():
    assert bootstrap([1,2,3],100,7) == bootstrap([1,2,3],100,7)


def test_null_verdict_is_wrong_without_becoming_macro_class():
    result=calculate([row() | {"gold_overall":"approvable","overall":None}])
    assert result["verdict_macro_f1"] == 0.0
