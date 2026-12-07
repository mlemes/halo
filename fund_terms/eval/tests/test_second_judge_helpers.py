import json

import pytest

from fteval.__main__ import (
    clean_row, cohen_kappa, file_sha256, judge_identity, optional_stages, persisted_judge_sample, prediction_digest,
    sha256_json, summarize,
)


class Response:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        pass

    def json(self):
        return {"choices": [{"message": {"content": self.content}}]}


def make_case():
    gold = {"overall": "not_approvable", "findings": [{
        "type": "conflict", "clause_id": "c1", "provision_ids": ["p-1"],
        "explanation": "Lending is forbidden.",
        "edit": {"current_span": "The fund may lend freely.", "replacement_span": "The fund may not lend."},
        "question": None}]}
    return {"id": "k1", "country": "US", "slice": "standard", "version_label": "viola_norma",
            "messages": [{"role": "user", "content": "Rules [p-1] a rule.\n\n[DOCUMENT]\nThe fund may lend freely."},
                         {"role": "assistant", "content": json.dumps(gold)}]}


def write_scores(out, case, models):
    """The current score rows of ``models`` (optional_stages takes them instead of reading scores.jsonl)."""
    score = clean_row(case, {"raw": case["messages"][1]["content"]}, "", 0)
    return [{**score, "model": model, "prediction_sha256": "digest-" + model} for model in models]


def test_second_judge_shares_prompt_provider_and_cache(tmp_path, monkeypatch):
    import httpx
    case = make_case()
    out = tmp_path / "run"; out.mkdir()
    scores = write_scores(out, case, ["one", "two"])
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return Response('{"acceptable":true,"reason":"ok"}')

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setenv("PRIMARY_KEY", "p")
    monkeypatch.setenv("SECOND_KEY", "s")
    ec = {"judge": {"enabled": True, "api_key_env": "PRIMARY_KEY", "model": "primary/model",
                    "base_url": "https://primary.test/v1", "provider": {"only": ["baseten"]}, "max_cases": 5,
                    "second": {"model": "second/model", "base_url": "https://second.test/v1/",
                               "api_key_env": "SECOND_KEY"}}}
    optional_stages(out, ec, {}, ["one", "two"], [case], tmp_path / "eval.yaml", scores)
    primary = [c for c in calls if c[1]["json"]["model"] == "primary/model"]
    second = [c for c in calls if c[1]["json"]["model"] == "second/model"]
    assert len(primary) == 1 and len(second) == 1
    assert primary[0][1]["json"]["provider"] == {"only": ["baseten"]}
    assert "provider" not in second[0][1]["json"]
    assert second[0][0] == "https://second.test/v1/chat/completions"
    assert second[0][1]["headers"] == {"Authorization": "Bearer s"}
    prompt = primary[0][1]["json"]["messages"][0]["content"]
    assert second[0][1]["json"]["messages"] == [{"role": "user", "content": prompt}]
    assert second[0][1]["json"]["temperature"] == 0
    rows = [json.loads(x) for x in (out / "judge_second.jsonl").read_text().splitlines()]
    assert len(rows) == 2
    assert {r["model"] for r in rows} == {"one", "two"}
    assert all(r["edit_acceptability"] == 1.0 and r["reason"] == "ok" for r in rows)
    before = len(calls)
    optional_stages(out, ec, {}, ["one", "two"], [case], tmp_path / "eval.yaml", scores)
    assert len(calls) == before  # both judges are cached by digest


def test_second_judge_uses_its_own_provider_and_caches_errors(tmp_path, monkeypatch):
    import httpx
    case = make_case()
    out = tmp_path / "run"; out.mkdir()
    scores = write_scores(out, case, ["m"])
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        if kwargs["json"]["model"] == "second/model":
            raise RuntimeError("boom")
        return Response('{"acceptable":true,"reason":"ok"}')

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setenv("PRIMARY_KEY", "p")
    monkeypatch.setenv("SECOND_KEY", "s")
    ec = {"judge": {"enabled": True, "api_key_env": "PRIMARY_KEY", "model": "primary/model",
                    "base_url": "https://primary.test/v1", "max_cases": 5,
                    "second": {"model": "second/model", "base_url": "https://second.test/v1",
                               "api_key_env": "SECOND_KEY",
                               "provider": {"only": ["nebius"], "allow_fallbacks": False}}}}
    optional_stages(out, ec, {}, ["m"], [case], tmp_path / "eval.yaml", scores)
    second = [c for c in calls if c[1]["json"]["model"] == "second/model"]
    assert len(second) == 1
    assert second[0][1]["json"]["provider"] == {"only": ["nebius"], "allow_fallbacks": False}
    rows = [json.loads(x) for x in (out / "judge_second.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["model"] == "m" and "boom" in rows[0]["error"]
    assert "edit_acceptability" not in rows[0]
    primary = [json.loads(x) for x in (out / "judge.jsonl").read_text().splitlines()]
    assert all(r["edit_acceptability"] == 1.0 for r in primary)
    before = len(calls)
    optional_stages(out, ec, {}, ["m"], [case], tmp_path / "eval.yaml", scores)
    assert len(calls) == before


@pytest.mark.parametrize("second", [
    {"model": "second/model", "base_url": "https://second.test/v1"},
    {"model": "second/model", "base_url": "https://second.test/v1", "api_key_env": ""},
    {"model": "second/model", "base_url": "https://second.test/v1", "api_key_env": "MISSING_SECOND_KEY"},
])
def test_second_judge_without_key_makes_no_request(tmp_path, monkeypatch, second):
    import httpx
    case = make_case()
    out = tmp_path / "run"; out.mkdir()
    scores = write_scores(out, case, ["m"])
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return Response('{"acceptable":true,"reason":"ok"}')

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setenv("PRIMARY_KEY", "p")
    monkeypatch.delenv("MISSING_SECOND_KEY", raising=False)
    ec = {"judge": {"enabled": True, "api_key_env": "PRIMARY_KEY", "model": "primary/model",
                    "base_url": "https://primary.test/v1", "max_cases": 5, "second": second}}
    optional_stages(out, ec, {}, ["m"], [case], tmp_path / "eval.yaml", scores)
    assert len(calls) == 1 and calls[0][1]["json"]["model"] == "primary/model"
    assert not (out / "judge_second.jsonl").exists()


def test_second_judge_records_question_acceptability(tmp_path, monkeypatch):
    import httpx
    gold = {"overall": "insufficient_information", "findings": [{
        "type": "insufficient_information", "clause_id": "c2", "provision_ids": ["p-2"],
        "explanation": "The borrowing limit is missing.", "edit": None,
        "question": "What is the fund's borrowing limit?"}]}
    case = {"id": "k2", "country": "BR", "slice": "standard", "version_label": "viola_norma",
            "messages": [{"role": "user", "content": "Rules [p-2] a rule.\n\n[DOCUMENT]\nThe fund may borrow."},
                         {"role": "assistant", "content": json.dumps(gold)}]}
    out = tmp_path / "run"; out.mkdir()
    scores = write_scores(out, case, ["m"])

    def fake_post(url, **kwargs):
        if kwargs["json"]["model"] == "second/model":
            return Response('{"acceptable":false,"reason":"too vague"}')
        return Response('{"acceptable":true,"reason":"ok"}')

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setenv("PRIMARY_KEY", "p")
    monkeypatch.setenv("SECOND_KEY", "s")
    ec = {"judge": {"enabled": True, "api_key_env": "PRIMARY_KEY", "model": "primary/model",
                    "base_url": "https://primary.test/v1", "max_cases": 5,
                    "second": {"model": "second/model", "base_url": "https://second.test/v1",
                               "api_key_env": "SECOND_KEY"}}}
    optional_stages(out, ec, {}, ["m"], [case], tmp_path / "eval.yaml", scores)
    rows = [json.loads(x) for x in (out / "judge_second.jsonl").read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["question_acceptability"] == 0.0 and rows[0]["reason"] == "too vague"
    assert "edit_acceptability" not in rows[0]


PRIMARY = {"model": "primary/model", "base_url": "https://primary.test/v1"}
SECOND = {"model": "second/model", "base_url": "https://second.test/v1", "api_key_env": "SECOND_KEY"}
IDENTITIES = {"primary": judge_identity(PRIMARY, True), "second": judge_identity(SECOND, False)}


def write_report_run(tmp_path, second=None, judge_enabled=True):
    case = make_case()
    out = tmp_path / "report"; out.mkdir()
    judge = {"enabled": judge_enabled}
    if second is not None:
        judge["second"] = second
    judges = {k: v for k, v in IDENTITIES.items() if k == "primary" or second is not None}
    manifest = {"config": {"baseline": "m", "judge": judge}, "model_identities": {"m": {}}, "models": {"m": {}},
                "identity": {"case_ids": ["k1"], "seeds": [0], "judges": judges if judge_enabled else {}}}
    (out / "manifest.json").write_text(json.dumps(manifest))
    prediction = {"model": "m", "case_id": "k1", "seed": 0, "raw": case["messages"][1]["content"]}
    (out / "predictions.jsonl").write_text(json.dumps(prediction) + "\n")
    score = clean_row(case, prediction, "m", 0)
    score["prediction_sha256"] = prediction_digest(prediction)
    (out / "scores.jsonl").write_text(json.dumps(score) + "\n")
    return out


def write_judge_rows(out, primary, second):
    digest = json.loads((out / "scores.jsonl").read_text())["prediction_sha256"]
    for name, slot, rows in (("judge.jsonl", "primary", primary), ("judge_second.jsonl", "second", second)):
        with (out / name).open("w") as f:
            for pair, value in rows:
                row = {"key": slot + pair, "model": "m", "judge": sha256_json(IDENTITIES[slot]), "case_id": "k1", "seed": 0, "pair": pair, "prediction_sha256": digest}
                if isinstance(value, str):
                    row["error"] = value
                else:
                    row["edit_acceptability"] = value
                    row["reason"] = "r"
                f.write(json.dumps(row) + "\n")


ROWS_P = [("d1", 1.0), ("d2", 1.0), ("d3", 0.0), ("d4", 0.0), ("d5", 1.0)]
ROWS_S = [("d1", 1.0), ("d2", 0.0), ("d3", 0.0), ("d4", 1.0), ("d5", "boom")]


def write_sample(out, pairs):
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["config"]["judge"]["max_cases"] = len(pairs)
    manifest_path.write_text(json.dumps(manifest))
    (out / "judge_sample.json").write_text(json.dumps({"max_cases": len(pairs), "models": {"m": [["k1", 0, p] for p in pairs]}}))


def test_summarize_adds_second_means_agreement_and_kappa(tmp_path, monkeypatch):
    out = write_report_run(tmp_path, second=SECOND)
    write_judge_rows(out, ROWS_P, ROWS_S)
    write_sample(out, ["d1", "d2", "d3", "d4", "d5"])  # the pairs the run selected, persisted by the judge stage
    report = summarize(out)
    partner = report["models"]["m"]["partner"]
    # a pair of the second judge errored: its mean is withheld
    assert "edit_acceptability_second" not in partner and "question_acceptability_second" not in partner
    assert partner["judge_agreement"] == 0.5
    assert partner["judge_agreement_n"] == 4
    assert partner["judge_kappa"] == 0.0
    assert "boom" in partner["judge_second_error"]
    text = (out / "report.md").read_text()
    assert "### second judge" in text
    assert "- m: measured" in text.split("### second judge", 1)[1]


def test_agreement_counts_only_the_persisted_sample(tmp_path):
    out = write_report_run(tmp_path, second=SECOND)
    write_judge_rows(out, ROWS_P, [("d1", 1.0), ("d2", 0.0), ("d3", 0.0), ("d4", 1.0), ("d5", 0.0)])
    write_sample(out, ["d1", "d2"])  # a smaller cap: d3..d5 lie outside the sample and must not count
    partner = summarize(out)["models"]["m"]["partner"]
    assert partner["judge_agreement_n"] == 2 and partner["judge_agreement"] == 0.5


def test_agreement_is_withheld_when_the_sample_membership_is_unknown(tmp_path):
    out = write_report_run(tmp_path, second=SECOND)  # no dataset on hand and no judge_sample.json
    write_judge_rows(out, ROWS_P, ROWS_S)
    partner = summarize(out)["models"]["m"]["partner"]
    assert partner["judge_agreement"] is None and partner["judge_kappa"] is None and partner["judge_agreement_n"] == 0
    assert "membership" in partner["judge_second_error"]
    assert "- m: error:" in (out / "report.md").read_text().split("### second judge", 1)[1]


def test_agreement_is_withheld_when_the_saved_sample_has_an_old_cap(tmp_path):
    out = write_report_run(tmp_path, second=SECOND)
    write_judge_rows(out, ROWS_P, ROWS_S)
    write_sample(out, ["d1", "d2", "d3"])
    path = out / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["config"]["judge"]["max_cases"] = 1
    path.write_text(json.dumps(manifest))
    partner = summarize(out)["models"]["m"]["partner"]
    assert partner["judge_agreement_n"] == 0
    assert partner["judge_agreement"] is None and partner["judge_kappa"] is None


def test_legacy_sample_cannot_borrow_the_cap_of_another_model(tmp_path):
    out = write_report_run(tmp_path, second=SECOND)
    case = make_case()
    dataset = tmp_path / "cases.jsonl"
    dataset.write_text(json.dumps(case) + "\n")
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["config"]["dataset"] = str(dataset)
    manifest["config"]["judge"]["max_cases"] = 2
    manifest["dataset_sha256"] = file_sha256(dataset)
    manifest["identity"]["seeds"] = [0, 1]
    manifest_path.write_text(json.dumps(manifest))
    write_judge_rows(out, [("0:0", 1.0)], [("0:0", 1.0)])
    for filename in ("predictions.jsonl", "scores.jsonl"):
        path = out / filename
        row = json.loads(path.read_text())
        with path.open("a") as handle:
            handle.write(json.dumps({**row, "seed": 1}) + "\n")
    for filename, verdict in (("judge.jsonl", 1.0), ("judge_second.jsonl", 0.0)):
        path = out / filename
        row = json.loads(path.read_text())
        with path.open("a") as handle:
            handle.write(json.dumps({**row, "seed": 1, "edit_acceptability": verdict}) + "\n")
    sample_path = out / "judge_sample.json"
    sample_path.write_text(json.dumps({"max_cases": 2, "models": {
        "m": [["k1", 0, "0:0"]], "other": [["k1", 0, "0:0"], ["k1", 1, "0:0"]],
    }}))

    online = summarize(out)["models"]["m"]["partner"]
    assert online["judge_agreement_n"] == 2 and online["judge_agreement"] == 0.5
    dataset.unlink()
    offline = summarize(out)["models"]["m"]["partner"]
    assert offline["judge_agreement_n"] == 0
    assert offline["judge_agreement"] is None and offline["judge_kappa"] is None
    assert "edit_acceptability" not in offline and "edit_acceptability_second" not in offline

    sample_path.write_text(json.dumps({"models": {
        "m": {"max_cases": 2, "pairs": [["k1", 0, "0:0"], ["k1", 1, "0:0"]]},
    }}))
    assert summarize(out)["models"]["m"]["partner"] == online


def test_the_judge_stage_persists_the_pairs_it_selected(tmp_path, monkeypatch):
    import httpx
    case = make_case()
    out = tmp_path / "run"; out.mkdir()
    scores = write_scores(out, case, ["one", "two"])
    monkeypatch.setattr(httpx, "post", lambda *a, **k: Response('{"acceptable":true,"reason":"ok"}'))
    monkeypatch.setenv("PRIMARY_KEY", "p")
    ec = {"judge": {"enabled": True, "api_key_env": "PRIMARY_KEY", "model": "primary/model", "base_url": "https://primary.test/v1", "max_cases": 5}}
    optional_stages(out, ec, {}, ["one", "two"], [case], tmp_path / "eval.yaml", scores)
    saved = json.loads((out / "judge_sample.json").read_text())
    rows = [json.loads(x) for x in (out / "judge.jsonl").read_text().splitlines()]
    for model in ("one", "two"):
        entry = saved["models"][model]
        assert entry["max_cases"] == 5
        expected = {(r["case_id"], r["seed"], r["pair"]) for r in rows if r["model"] == model}
        assert len(expected) == 1
        assert persisted_judge_sample(out, model, 5) == expected
        assert persisted_judge_sample(out, model, 2) is None


def test_summarize_second_judge_error_status(tmp_path):
    out = write_report_run(tmp_path, second=SECOND)
    write_judge_rows(out, [("d1", 1.0)], [("d1", "boom")])
    report = summarize(out)
    partner = report["models"]["m"]["partner"]
    assert partner["judge_agreement_n"] == 0
    assert partner["judge_agreement"] is None
    assert partner["judge_kappa"] is None
    assert "- m: error: boom" in (out / "report.md").read_text()


def test_summarize_second_judge_disabled_status(tmp_path):
    out = write_report_run(tmp_path, second=SECOND, judge_enabled=False)
    report = summarize(out)
    partner = report["models"]["m"]["partner"]
    assert partner["judge_agreement_n"] == 0 and partner["judge_kappa"] is None
    assert "- m: disabled" in (out / "report.md").read_text()


def test_summarize_omits_second_keys_without_config(tmp_path):
    out = write_report_run(tmp_path, second=None)
    write_judge_rows(out, [("d1", 1.0)], [])
    report = summarize(out)
    partner = report["models"]["m"]["partner"]
    assert not any(k.startswith("judge_agreement") or k.endswith("_second") for k in partner)
    assert "second judge" not in (out / "report.md").read_text()


def test_cohen_kappa_edge_cases():
    assert cohen_kappa([]) is None
    assert cohen_kappa([(1.0, 1.0)]) is None
    assert cohen_kappa([(1.0, 0.0), (0.0, 1.0)]) == -1.0
    assert cohen_kappa([(1.0, 1.0), (1.0, 0.0), (0.0, 0.0), (0.0, 1.0)]) == 0.0
