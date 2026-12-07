import json

import pytest

from fteval.__main__ import clean_row, cohen_kappa, optional_stages, summarize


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
    score = clean_row(case, {"raw": case["messages"][1]["content"]}, "", 0)
    with (out / "scores.jsonl").open("w") as f:
        for model in models:
            f.write(json.dumps({**score, "model": model}) + "\n")


def test_second_judge_shares_prompt_provider_and_cache(tmp_path, monkeypatch):
    import httpx
    case = make_case()
    out = tmp_path / "run"; out.mkdir()
    write_scores(out, case, ["one", "two"])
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
    optional_stages(out, ec, {}, ["one", "two"], [case], tmp_path / "eval.yaml")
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
    optional_stages(out, ec, {}, ["one", "two"], [case], tmp_path / "eval.yaml")
    assert len(calls) == before  # both judges are cached by digest


def test_second_judge_uses_its_own_provider_and_caches_errors(tmp_path, monkeypatch):
    import httpx
    case = make_case()
    out = tmp_path / "run"; out.mkdir()
    write_scores(out, case, ["m"])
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
    optional_stages(out, ec, {}, ["m"], [case], tmp_path / "eval.yaml")
    second = [c for c in calls if c[1]["json"]["model"] == "second/model"]
    assert len(second) == 1
    assert second[0][1]["json"]["provider"] == {"only": ["nebius"], "allow_fallbacks": False}
    rows = [json.loads(x) for x in (out / "judge_second.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["model"] == "m" and "boom" in rows[0]["error"]
    assert "edit_acceptability" not in rows[0]
    primary = [json.loads(x) for x in (out / "judge.jsonl").read_text().splitlines()]
    assert all(r["edit_acceptability"] == 1.0 for r in primary)
    before = len(calls)
    optional_stages(out, ec, {}, ["m"], [case], tmp_path / "eval.yaml")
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
    write_scores(out, case, ["m"])
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return Response('{"acceptable":true,"reason":"ok"}')

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setenv("PRIMARY_KEY", "p")
    monkeypatch.delenv("MISSING_SECOND_KEY", raising=False)
    ec = {"judge": {"enabled": True, "api_key_env": "PRIMARY_KEY", "model": "primary/model",
                    "base_url": "https://primary.test/v1", "max_cases": 5, "second": second}}
    optional_stages(out, ec, {}, ["m"], [case], tmp_path / "eval.yaml")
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
    write_scores(out, case, ["m"])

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
    optional_stages(out, ec, {}, ["m"], [case], tmp_path / "eval.yaml")
    rows = [json.loads(x) for x in (out / "judge_second.jsonl").read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["question_acceptability"] == 0.0 and rows[0]["reason"] == "too vague"
    assert "edit_acceptability" not in rows[0]


def write_report_run(tmp_path, second=None, judge_enabled=True):
    case = make_case()
    out = tmp_path / "report"; out.mkdir()
    judge = {"enabled": judge_enabled}
    if second is not None:
        judge["second"] = second
    manifest = {"config": {"seeds": [0], "baseline": "m", "judge": judge}, "models": {"m": {}}}
    (out / "manifest.json").write_text(json.dumps(manifest))
    score = clean_row(case, {"raw": case["messages"][1]["content"]}, "m", 0)
    (out / "scores.jsonl").write_text(json.dumps(score) + "\n")
    return out


def write_judge_rows(out, primary, second):
    with (out / "judge.jsonl").open("w") as f:
        for key, value in primary:
            f.write(json.dumps({"key": key, "edit_acceptability": value, "reason": "r", "model": "m"}) + "\n")
    with (out / "judge_second.jsonl").open("w") as f:
        for key, value in second:
            row = {"key": key, "model": "m"}
            if isinstance(value, str):
                row["error"] = value
            else:
                row["edit_acceptability"] = value
                row["reason"] = "r"
            f.write(json.dumps(row) + "\n")


SECOND = {"model": "second/model", "base_url": "https://second.test/v1", "api_key_env": "SECOND_KEY"}


def test_summarize_adds_second_means_agreement_and_kappa(tmp_path, monkeypatch):
    out = write_report_run(tmp_path, second=SECOND)
    write_judge_rows(out, [("d1", 1.0), ("d2", 1.0), ("d3", 0.0), ("d4", 0.0), ("d5", 1.0)],
                     [("d1", 1.0), ("d2", 0.0), ("d3", 0.0), ("d4", 1.0), ("d5", "boom")])
    report = summarize(out)
    partner = report["models"]["m"]["partner"]
    assert partner["edit_acceptability_second"] == 0.5
    assert "question_acceptability_second" not in partner
    assert partner["judge_agreement"] == 0.5
    assert partner["judge_agreement_n"] == 4
    assert partner["judge_kappa"] == 0.0
    assert "boom" in partner["judge_second_error"]
    text = (out / "report.md").read_text()
    assert "### second judge" in text
    assert "- m: measured" in text.split("### second judge", 1)[1]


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
