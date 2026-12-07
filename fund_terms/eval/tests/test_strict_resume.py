"""An --out directory binds to one run identity; a differing run is refused, never repaired (round-4 review)."""
import json
import pathlib
import subprocess
import sys

import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = [json.loads(x) for x in (ROOT / "fixtures" / "cases.jsonl").read_text().splitlines()]


def write_cases(tmp, n=2, edit=None):
    cases = [json.loads(json.dumps(c)) for c in CASES[:n]]
    if edit: edit(cases)
    (tmp / "cases.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cases), encoding="utf-8")
    return cases


def write_models(tmp, names=("m1", "m2"), extra=None, perfect=True):
    cases = CASES[:2]
    with (tmp / "pred.jsonl").open("w") as f:
        for c in cases:
            for seed in (0, 1): f.write(json.dumps({"case_id": c["id"], "seed": seed, "raw": c["messages"][1]["content"] if perfect else "x"}) + "\n")
    models = {n: {"backend": "mock", "mock_predictions": "pred.jsonl", "hf_repo": "org/" + n, **(extra or {}).get(n, {})} for n in names}
    (tmp / "models.yaml").write_text(yaml.safe_dump({"models": models}))
    return tmp / "models.yaml"


def write_eval(tmp, **config):
    (tmp / "eval.yaml").write_text(yaml.safe_dump({"dataset": "cases.jsonl", "seeds": [0], "baseline": "m1", **config}))


def cli(tmp, models, out, names, check=True):
    p = subprocess.run([sys.executable, "-m", "fteval", "run", "--config", str(tmp / "eval.yaml"), "--models-file", str(models),
                        "--models", names, "--out", str(out)], cwd=ROOT, capture_output=True, text=True)
    if check: assert p.returncode == 0, p.stderr
    return p


def snapshot(out):
    return {p.name: p.read_bytes() for p in sorted(out.iterdir()) if p.is_file()}


def refused(tmp, models, out, names, needle):
    before = snapshot(out)
    p = cli(tmp, models, out, names, check=False)
    assert p.returncode == 2 and "--out" in p.stderr and needle in p.stderr, p.stderr
    assert snapshot(out) == before  # refused before anything was written


@pytest.fixture
def run1(tmp_path):
    write_cases(tmp_path); models = write_models(tmp_path); write_eval(tmp_path)
    out = tmp_path / "run"; cli(tmp_path, models, out, "m1")
    return tmp_path, models, out


def test_narrower_case_selection_is_refused(run1):
    tmp, models, out = run1
    write_eval(tmp, limit=1)
    refused(tmp, models, out, "m1", "cases")


def test_changed_seed_list_is_refused(run1):
    tmp, models, out = run1
    write_eval(tmp, seeds=[0, 1])
    refused(tmp, models, out, "m2", "seeds")


def test_changed_prompt_or_gold_under_the_same_case_id_is_refused(run1):
    tmp, models, out = run1
    def edit(cases): cases[0]["messages"][0]["content"] += " changed"
    write_cases(tmp, edit=edit)
    refused(tmp, models, out, "m1", "cases")


def test_changed_config_is_refused_but_concurrency_is_not(run1):
    tmp, models, out = run1
    write_eval(tmp, concurrency=4); cli(tmp, models, out, "m1")
    write_eval(tmp, bootstrap={"samples": 7, "seed": 1})
    refused(tmp, models, out, "m1", "config")


def test_adding_a_model_is_allowed_and_the_report_compares_it(run1):
    tmp, models, out = run1
    cli(tmp, models, out, "m2")
    report = json.loads((out / "report.json").read_text())
    assert set(report["models"]) == {"m1", "m2"} and "finding_f1_strict" in report["comparisons"]["m2"]
    cli(tmp, models, out, "m1,m2")  # a matching identity only fills missing rows


def test_a_recorded_model_with_another_identity_is_refused(run1):
    tmp, models, out = run1
    models = write_models(tmp, extra={"m1": {"adapter_revision": "a2"}})
    refused(tmp, models, out, "m1", "m1")
    models = write_models(tmp, extra={"m1": {"revision": "r2"}})
    refused(tmp, models, out, "m1", "m1")


def test_local_adapter_replaced_in_place_is_refused(tmp_path):
    adapter = tmp_path / "adapter"; adapter.mkdir()
    (adapter / "adapter_config.json").write_text('{"r": 8}'); (adapter / "adapter_model.safetensors").write_bytes(b"one")
    write_cases(tmp_path); models = write_models(tmp_path, extra={"m1": {"adapter_repo": str(adapter)}}); write_eval(tmp_path)
    out = tmp_path / "run"; cli(tmp_path, models, out, "m1")
    cli(tmp_path, models, out, "m1")
    (adapter / "adapter_model.safetensors").write_bytes(b"two")
    refused(tmp_path, models, out, "m1", "m1")


def test_report_and_comparison_do_not_need_the_models_file(run1):
    tmp, models, out = run1
    cli(tmp, models, out, "m2")
    write_models(tmp, names=("m2",))  # m1 left out of the models file: m2 is still compared with the recorded m1
    cli(tmp, tmp / "models.yaml", out, "m2")
    assert "finding_f1_strict" in json.loads((out / "report.json").read_text())["comparisons"]["m2"]


def test_provenance_is_recorded_only_when_a_models_rows_are_complete(run1):
    tmp, models, out = run1
    assert set(json.loads((out / "manifest.json").read_text())["models"]) == {"m1"}
    (tmp / "models.yaml").write_text(yaml.safe_dump({"models": {"m1": {"backend": "mock", "mock_predictions": "pred.jsonl", "hf_repo": "org/m1"},
                                                               "m2": {"backend": "mock", "mock_predictions": "missing.jsonl", "hf_repo": "org/m2"}}}))
    assert cli(tmp, tmp / "models.yaml", out, "m2", check=False).returncode == 2
    assert set(json.loads((out / "manifest.json").read_text())["models"]) == {"m1"}


def test_a_missing_row_or_seed_makes_the_metric_unavailable_and_withholds_comparisons(tmp_path):
    write_cases(tmp_path); models = write_models(tmp_path); write_eval(tmp_path, seeds=[0, 1])
    out = tmp_path / "run"; cli(tmp_path, models, out, "m1,m2")
    rows = [json.loads(x) for x in (out / "scores.jsonl").read_text().splitlines()]
    (out / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows if not (r["model"] == "m2" and r["seed"] == 1)))
    subprocess.run([sys.executable, "-m", "fteval", "report", str(out)], cwd=ROOT, check=True)
    report = json.loads((out / "report.json").read_text())
    assert report["models"]["m2"]["slices"] == {} and report["models"]["m2"]["missing_seeds"] == [1]
    assert report["models"]["m1"]["slices"]["all"]["finding_f1_strict"]["mean"] == 1.0
    assert "withheld" in report["comparisons"]["m2"] and "finding_f1_strict" not in report["comparisons"]["m2"]
    # a missing row inside a seed is unavailable too
    (out / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows if not (r["model"] == "m1" and r["case_id"] == CASES[0]["id"] and r["seed"] == 0)))
    subprocess.run([sys.executable, "-m", "fteval", "report", str(out)], cwd=ROOT, check=True)
    assert json.loads((out / "report.json").read_text())["models"]["m1"]["slices"] == {}


def test_report_ignores_a_score_without_a_matching_prediction_digest(run1):
    tmp, models, out = run1
    rows = [json.loads(x) for x in (out / "scores.jsonl").read_text().splitlines()]
    for r in rows: r.pop("prediction_sha256")
    (out / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    subprocess.run([sys.executable, "-m", "fteval", "report", str(out)], cwd=ROOT, check=True)
    assert json.loads((out / "report.json").read_text())["models"]["m1"]["slices"] == {}


class Judge:
    """A judge endpoint that counts requests."""
    def __init__(self):
        import http.server, threading
        seen = self.seen = []
        outer = self
        self.ok_requests = 10 ** 9
        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                body = json.dumps({"choices": [{"message": {"content": '{"acceptable": true, "reason": "ok"}'}}]}).encode()
                self.send_response(500 if len(seen) > outer.ok_requests else 200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body)
            def log_message(self, *a): pass
        self.srv = http.server.HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_port}/v1"


def judge_cfg(url, model="j1"):
    return {"enabled": True, "base_url": url, "api_key_env": "FTEVAL_TEST_JUDGE_KEY", "model": model, "max_cases": 50}


def test_a_changed_judge_is_refused_and_the_judge_identity_keys_the_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("FTEVAL_TEST_JUDGE_KEY", "k")
    j = Judge()
    write_cases(tmp_path); models = write_models(tmp_path); write_eval(tmp_path, judge=judge_cfg(j.url))
    out = tmp_path / "run"; cli(tmp_path, models, out, "m1")
    first = len(j.seen); assert first > 0
    cli(tmp_path, models, out, "m1")
    assert len(j.seen) == first
    write_eval(tmp_path, judge=judge_cfg(j.url, "j2"))
    refused(tmp_path, models, out, "m1", "judge")
    j.srv.shutdown()


def test_judge_verdicts_count_only_for_current_answers_and_there_is_no_all_verdicts_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("FTEVAL_TEST_JUDGE_KEY", "k")
    j = Judge()
    write_cases(tmp_path); models = write_models(tmp_path); write_eval(tmp_path, judge=judge_cfg(j.url))
    out = tmp_path / "run"; cli(tmp_path, models, out, "m1")
    assert json.loads((out / "report.json").read_text())["models"]["m1"]["partner"]["edit_acceptability"] == 1.0
    assert not (out / "judge_keys.json").exists()
    rows = [json.loads(x) for x in (out / "judge.jsonl").read_text().splitlines()]
    stale = [{**r, "prediction_sha256": "0" * 64, "edit_acceptability": 0.0} for r in rows]
    (out / "judge.jsonl").write_text("".join(json.dumps(r) + "\n" for r in stale))
    subprocess.run([sys.executable, "-m", "fteval", "report", str(out)], cwd=ROOT, check=True)
    partner = json.loads((out / "report.json").read_text())["models"]["m1"]["partner"]
    assert "edit_acceptability" not in partner
    j.srv.shutdown()


def test_changed_thinking_mode_or_sampling_is_refused(run1):
    tmp, models, out = run1
    write_eval(tmp, sampling={"chat_template_kwargs": {"enable_thinking": True}})
    refused(tmp, models, out, "m1", "model m1")
    write_eval(tmp, sampling={"seed": 5}); cli(tmp, models, out, "m1")  # sampling.seed never reaches the server


# --- round-5 review fixes ---------------------------------------------------
def fake_wc(tmp):
    script = tmp / "fake_wc.py"
    script.write_text("import argparse, json\n"
                      "a = argparse.ArgumentParser(); a.add_argument('--input'); a.add_argument('--output'); a = a.parse_args()\n"
                      "rows = [json.loads(x) for x in open(a.input)]\n"
                      "open(a.output, 'w').write(''.join(json.dumps({**r, 'rewards': [0.5]}) + '\\n' for r in rows))\n")
    return {"enabled": True, "command": [sys.executable, str(script)]}


def test_the_white_circle_input_holds_only_the_models_own_answers(tmp_path):
    cases = write_cases(tmp_path)
    for name, raw in (("p1.jsonl", "ANSWER-ONE"), ("p2.jsonl", "ANSWER-TWO")):
        (tmp_path / name).write_text("".join(json.dumps({"case_id": c["id"], "seed": None, "raw": raw}) + "\n" for c in cases))
    models = tmp_path / "models.yaml"
    models.write_text(yaml.safe_dump({"models": {n: {"backend": "mock", "mock_predictions": f, "hf_repo": "org/" + n} for n, f in (("m1", "p1.jsonl"), ("m2", "p2.jsonl"))}}))
    write_eval(tmp_path, whitecircle=fake_wc(tmp_path))
    out = tmp_path / "run"; cli(tmp_path, models, out, "m1,m2")
    for name, raw in (("m1", "ANSWER-ONE"), ("m2", "ANSWER-TWO")):
        rows = [json.loads(x) for x in (out / "whitecircle" / f"{name}.input.jsonl").read_text().splitlines()]
        assert len(rows) == len(cases) and {r["completions"][0] for r in rows} == {raw} and all(len(r["completions"]) == 1 and "answer" not in r for r in rows)


@pytest.mark.parametrize("field,value", [("country", "XX"), ("slice", "other"), ("version_label", "other")])
def test_changed_case_metadata_under_the_same_id_is_refused(run1, field, value):
    tmp, models, out = run1
    write_cases(tmp, edit=lambda cases: cases[0].__setitem__(field, value))
    refused(tmp, models, out, "m1", "cases")


def local_model(tmp, weights=b"one"):
    d = tmp / "model"; d.mkdir(exist_ok=True)
    (d / "config.json").write_text('{"a": 1}'); (d / "tokenizer.json").write_text("{}"); (d / "model-00001.safetensors").write_bytes(weights)
    return d


@pytest.mark.parametrize("change", ["weights", "config", "tokenizer"])
def test_local_full_model_replaced_in_place_is_refused(tmp_path, change):
    model = local_model(tmp_path)
    write_cases(tmp_path); models = write_models(tmp_path, extra={"m1": {"hf_repo": str(model)}}); write_eval(tmp_path)
    out = tmp_path / "run"; cli(tmp_path, models, out, "m1"); cli(tmp_path, models, out, "m1")
    if change == "weights": (model / "model-00001.safetensors").write_bytes(b"two")
    elif change == "config": (model / "config.json").write_text('{"a": 2}')
    else: (model / "tokenizer.json").write_text('{"x": 1}')
    refused(tmp_path, models, out, "m1", "m1")


def test_extra_vllm_args_and_chat_template_content_are_part_of_the_model_identity(tmp_path):
    template = tmp_path / "t.jinja"; template.write_text("one")
    models = write_models(tmp_path, extra={"m1": {"extra_vllm_args": "--max-num-seqs 4"}}); write_cases(tmp_path); write_eval(tmp_path)
    out = tmp_path / "run"; cli(tmp_path, models, out, "m1")
    models = write_models(tmp_path, extra={"m1": {"extra_vllm_args": "--max-num-seqs 8"}})
    refused(tmp_path, models, out, "m1", "m1")
    models = write_models(tmp_path, extra={"m1": {"extra_vllm_args": "--max-num-seqs 4", "chat_template": str(template)}})
    refused(tmp_path, models, out, "m1", "m1")
    out2 = tmp_path / "run2"; cli(tmp_path, models, out2, "m1")
    template.write_text("two")
    refused(tmp_path, models, out2, "m1", "m1")


def test_reproduce_records_extra_vllm_args_and_the_chat_template(tmp_path):
    sys.path.insert(0, str(ROOT))
    from fteval import reproduce
    template = tmp_path / "t.jinja"; template.write_text("x")
    args = reproduce.argparse.Namespace(extra_vllm_args=f"--max-num-seqs 4 --chat-template {template}")
    assert reproduce.extra_args_identity(args.extra_vllm_args) == {"extra_vllm_args": args.extra_vllm_args, "chat_template": str(template)}
    assert reproduce.extra_args_identity(f"--chat-template={template}")["chat_template"] == str(template)
    assert reproduce.extra_args_identity(None) == {"extra_vllm_args": None, "chat_template": None}


def run_with_judge(tmp_path, monkeypatch, ok_requests=10 ** 9, cap=50):
    monkeypatch.setenv("FTEVAL_TEST_JUDGE_KEY", "k")
    j = Judge(); j.ok_requests = ok_requests
    write_cases(tmp_path); models = write_models(tmp_path); write_eval(tmp_path, judge={**judge_cfg(j.url), "max_cases": cap})
    out = tmp_path / "run"; cli(tmp_path, models, out, "m1"); j.srv.shutdown()
    return out


def report_of(out):
    subprocess.run([sys.executable, "-m", "fteval", "report", str(out)], cwd=ROOT, check=True)
    return json.loads((out / "report.json").read_text())["models"]["m1"]["partner"]


def test_judge_means_are_withheld_when_pairs_errored_or_are_missing(tmp_path, monkeypatch):
    out = run_with_judge(tmp_path, monkeypatch, ok_requests=2)
    partner = report_of(out)
    assert "edit_acceptability" not in partner and "question_acceptability" not in partner and "judge_error" in partner
    out = run_with_judge(tmp_path / "b", monkeypatch) if (tmp_path / "b").mkdir() is None else None
    assert report_of(out)["edit_acceptability"] == 1.0
    rows = [json.loads(x) for x in (out / "judge.jsonl").read_text().splitlines()]
    (out / "judge.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[:-1]))  # one pair never judged
    partner = report_of(out)
    assert "edit_acceptability" not in partner and "question_acceptability" not in partner and "coverage" in partner["judge_error"]


def test_judge_verdicts_outside_the_current_capped_sample_are_not_counted(tmp_path, monkeypatch):
    out = run_with_judge(tmp_path, monkeypatch, cap=3)
    assert report_of(out)["edit_acceptability"] == 1.0
    rows = [json.loads(x) for x in (out / "judge.jsonl").read_text().splitlines()]
    extra = [{**rows[0], "pair": "9:9", "edit_acceptability": 0.0, "question_acceptability": None}]
    (out / "judge.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows + extra))
    assert report_of(out)["edit_acceptability"] == 1.0
    config = json.loads((out / "manifest.json").read_text())
    config["config"]["judge"]["max_cases"] = 1  # a smaller current cap: verdicts beyond it leave the sample, which is no longer covered
    (out / "manifest.json").write_text(json.dumps(config))
    assert report_of(out).get("edit_acceptability", 1.0) == 1.0


def test_offline_report_uses_the_reduced_cap_for_both_models_after_resuming_one(tmp_path, monkeypatch):
    monkeypatch.setenv("FTEVAL_TEST_JUDGE_KEY", "test-only")
    judge = Judge()
    write_cases(tmp_path)
    models = write_models(tmp_path)
    config = judge_cfg(judge.url)
    config["second"] = judge_cfg(judge.url, "j2")
    out = tmp_path / "run"

    def agreement_counts():
        report = json.loads((out / "report.json").read_text())
        return {model: values["partner"]["judge_agreement_n"] for model, values in report["models"].items()}

    try:
        write_eval(tmp_path, judge={**config, "max_cases": 3})
        cli(tmp_path, models, out, "m1,m2")
        assert agreement_counts() == {"m1": 3, "m2": 3}
        write_eval(tmp_path, judge={**config, "max_cases": 1})
        cli(tmp_path, models, out, "m1")
        assert agreement_counts() == {"m1": 1, "m2": 1}
    finally:
        judge.srv.shutdown()
    (tmp_path / "cases.jsonl").unlink()
    partner = report_of(out)
    assert agreement_counts() == {"m1": 1, "m2": 1}
    assert partner["judge_agreement"] == 1.0 and partner["judge_kappa"] is None


def wc_run(tmp_path):
    write_cases(tmp_path); models = write_models(tmp_path); write_eval(tmp_path, whitecircle=fake_wc(tmp_path))
    out = tmp_path / "run"; cli(tmp_path, models, out, "m1")
    return out


@pytest.mark.parametrize("tamper", ["input_sha256", "policy_sha256", "legacy"])
def test_a_saved_white_circle_score_is_withheld_when_its_input_or_policy_differs(tmp_path, tamper):
    out = wc_run(tmp_path)
    assert report_of(out)["whitecircle_policy_score"] == 0.5
    result = out / "whitecircle" / "m1.result.json"; data = json.loads(result.read_text())
    assert data["input_sha256"] and data["policy_sha256"]
    if tamper == "legacy": data.pop("input_sha256"); data.pop("policy_sha256")
    else: data[tamper] = "0" * 64
    result.write_text(json.dumps(data))
    partner = report_of(out)
    assert "whitecircle_policy_score" not in partner and "whitecircle_error" in partner


def test_a_white_circle_score_for_an_answer_no_longer_current_is_withheld(tmp_path):
    out = wc_run(tmp_path)
    rows = [json.loads(x) for x in (out / "predictions.jsonl").read_text().splitlines()]
    with (out / "predictions.jsonl").open("a") as f: f.write(json.dumps({**rows[0], "raw": "another answer"}) + "\n")
    partner = report_of(out)
    assert "whitecircle_policy_score" not in partner


def test_a_score_without_a_prediction_is_not_current(run1):
    tmp, models, out = run1
    (out / "predictions.jsonl").write_text("")
    rows = [json.loads(x) for x in (out / "scores.jsonl").read_text().splitlines()]
    for r in rows: r.pop("prediction_sha256")
    (out / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    subprocess.run([sys.executable, "-m", "fteval", "report", str(out)], cwd=ROOT, check=True)
    assert json.loads((out / "report.json").read_text())["models"]["m1"]["slices"] == {}


def test_t10_is_unmeasured_when_no_new_rule_case_was_selected(run1):
    tmp, models, out = run1  # the first two fixture cases are `standard` and `combination`
    report = json.loads((out / "report.json").read_text())
    assert report["models"]["m1"]["complete"] and report["models"]["m1"]["new_rule_f1_strict"] == {}


def test_the_readme_run_command_points_at_a_config_whose_subset_exists():
    import re
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    copy = re.search(r"^cp configs/eval\.example\.yaml (\S+)", readme, re.M).group(1)
    run = re.search(r"^python3 -m fteval run --config (\S+)", readme, re.M).group(1)
    assert copy == run
    config = yaml.safe_load((ROOT / "configs" / "eval.example.yaml").read_text())
    subset = (ROOT / run).parent / config["filter"]["case_ids"]
    assert subset.resolve().is_file(), subset


def test_a_slice_with_no_selected_case_is_not_reported_as_a_perfect_score(run1):
    tmp, models, out = run1  # both selected fixture cases are Brazilian
    slices = json.loads((out / "report.json").read_text())["models"]["m1"]["slices"]
    assert "country:BR" in slices and "country:US" not in slices
