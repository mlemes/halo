import json
import pathlib
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


ROOT=pathlib.Path(__file__).resolve().parents[1]


def test_perfect_mock_cli_and_report_rebuild(tmp_path):
    cases=[json.loads(x) for x in (ROOT/"fixtures/cases.jsonl").read_text().splitlines()]
    pred=tmp_path/"pred.jsonl"
    with pred.open("w") as f:
        for c in cases:
            for seed in (0,1): f.write(json.dumps({"case_id":c["id"],"seed":seed,"raw":c["messages"][1]["content"]})+"\n")
    models=tmp_path/"models.yaml"; models.write_text("models:\n  perfect:\n    backend: mock\n    mock_predictions: pred.jsonl\n")
    ev=tmp_path/"eval.yaml"; ev.write_text(f"dataset: {ROOT/'fixtures/cases.jsonl'}\nseeds: [0, 1]\nbaseline: perfect\nbootstrap: {{samples: 20, seed: 1}}\n")
    out=tmp_path/"run"
    cmd=[sys.executable,"-m","fteval","run","--config",str(ev),"--models-file",str(models),"--models","perfect","--out",str(out)]
    subprocess.run(cmd,cwd=ROOT,check=True)
    report=json.loads((out/"report.json").read_text())
    assert report["models"]["perfect"]["slices"]["all"]["finding_f1_strict"]["mean"] == 1.0
    before=(out/"report.json").read_bytes()
    subprocess.run([sys.executable,"-m","fteval","report",str(out)],cwd=ROOT,check=True)
    assert (out/"report.json").read_bytes() == before


def test_garbage_and_perturbed_mock_scores(tmp_path):
    cases=[json.loads(x) for x in (ROOT/"fixtures/cases.jsonl").read_text().splitlines()]
    models=tmp_path/"models.yaml"; ev=tmp_path/"eval.yaml"
    ev.write_text(f"dataset: {ROOT/'fixtures/cases.jsonl'}\nseeds: [0]\nbaseline: tested\n")
    for label, mutate in (("garbage",lambda c: "not json"),("perturbed",lambda c: json.dumps({**json.loads(c["messages"][1]["content"]),"findings":[]}))):
        pred=tmp_path/(label+".jsonl")
        with pred.open("w") as f:
            for c in cases: f.write(json.dumps({"case_id":c["id"],"seed":0,"raw":mutate(c)})+"\n")
        models.write_text(f"models:\n  tested:\n    backend: mock\n    mock_predictions: {pred.name}\n")
        out=tmp_path/label
        subprocess.run([sys.executable,"-m","fteval","run","--config",str(ev),"--models-file",str(models),"--models","tested","--out",str(out)],cwd=ROOT,check=True)
        result=json.loads((out/"report.json").read_text())["models"]["tested"]["slices"]["all"]
        assert result["finding_f1_strict"]["mean"] < 1.0


def test_paired_comparison_scores_unparsed_empty_gold_as_zero(tmp_path):
    cases=[json.loads(x) for x in (ROOT/"fixtures/cases.jsonl").read_text().splitlines()]
    perfect_pred=tmp_path/"perfect.jsonl"
    garbage_pred=tmp_path/"garbage.jsonl"
    with perfect_pred.open("w") as perfect, garbage_pred.open("w") as garbage:
        for c in cases:
            raw=c["messages"][1]["content"]
            for seed in (0,1):
                perfect.write(json.dumps({"case_id":c["id"],"seed":seed,"raw":raw})+"\n")
                garbage.write(json.dumps({"case_id":c["id"],"seed":seed,"raw":"not json"})+"\n")
    models=tmp_path/"models.yaml"
    models.write_text(f"models:\n  perfect:\n    backend: mock\n    mock_predictions: {perfect_pred.name}\n  garbage:\n    backend: mock\n    mock_predictions: {garbage_pred.name}\n")
    ev=tmp_path/"eval.yaml"
    ev.write_text(f"dataset: {ROOT/'fixtures/cases.jsonl'}\nseeds: [0, 1]\nbaseline: perfect\nbootstrap: {{samples: 20, seed: 1}}\n")
    out=tmp_path/"paired"
    subprocess.run([sys.executable,"-m","fteval","run","--config",str(ev),"--models-file",str(models),"--models","perfect,garbage","--out",str(out)],cwd=ROOT,check=True)
    comparison=json.loads((out/"report.json").read_text())["comparisons"]["garbage"]
    assert comparison["finding_f1_strict"]["delta"] == -1.0
    assert comparison["finding_f1_strict"]["ci95"] == [-1.0,-1.0]
    assert comparison["finding_recall_strict"]["delta"] == -1.0
    card=json.loads((out/"report.json").read_text())["scorecard"]
    for row in card[:2]:
        assert row["aggregation"] == "per_case"
        assert row["values"]["garbage"] == 0.0
        assert row["values"]["perfect"] == 1.0


def test_scorecard_keeps_status_for_each_challenger(tmp_path):
    cases=[json.loads(x) for x in (ROOT/"fixtures/cases.jsonl").read_text().splitlines()]
    files={}
    for name, transform in (("base",lambda raw:raw),("challenger_a",lambda raw:"not json"),("challenger_b",lambda raw:raw)):
        path=tmp_path/(name+".jsonl"); files[name]=path
        with path.open("w") as f:
            for c in cases: f.write(json.dumps({"case_id":c["id"],"seed":0,"raw":transform(c["messages"][1]["content"])})+"\n")
    models=tmp_path/"models.yaml"
    models.write_text("models:\n"+"".join(f"  {n}:\n    backend: mock\n    mock_predictions: {p.name}\n" for n,p in files.items()))
    ev=tmp_path/"eval.yaml"; ev.write_text(f"dataset: {ROOT/'fixtures/cases.jsonl'}\nseeds: [0]\nbaseline: base\nbootstrap: {{samples: 20, seed: 1}}\n")
    out=tmp_path/"status"
    subprocess.run([sys.executable,"-m","fteval","run","--config",str(ev),"--models-file",str(models),"--models","base,challenger_a,challenger_b","--out",str(out)],cwd=ROOT,check=True)
    row=next(r for r in json.loads((out/"report.json").read_text())["scorecard"] if r["id"]=="T1")
    assert row["status"] == row["statuses"]["challenger_a"]
    assert set(row["statuses"]) == {"challenger_a","challenger_b"}
    assert "challenger_b status" in (out/"report.md").read_text()


def test_openai_generation_retries_and_persists_concurrent_rows(tmp_path):
    state={"count":0}; lock=threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def do_POST(self):
            # Read the whole request body (about 280 kB per case) before answering. A handler that replies and closes
            # with the body unread makes the OS reset the connection, and whether the client sees the reply or the
            # reset is a race: the client then retries, the request count drifts and the test fails about half the time.
            self.rfile.read(int(self.headers["Content-Length"]))
            with lock:
                state["count"]+=1; count=state["count"]
            if count==1:
                self.send_response(500); self.send_header("Content-Length","0"); self.end_headers(); return
            body=json.dumps({"choices":[{"message":{"content":'{"overall":"approvable","findings":[]}'}}],"usage":{}}).encode()
            self.send_response(200); self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(body))); self.end_headers(); self.wfile.write(body)
    server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
    try:
        ev=tmp_path/"eval.yaml"; ev.write_text(f"dataset: {ROOT/'fixtures/cases.jsonl'}\nseeds: [0]\nconcurrency: 3\nbaseline: live\n")
        models=tmp_path/"models.yaml"; models.write_text(f"models:\n  live:\n    backend: openai\n    base_url: http://127.0.0.1:{server.server_port}/v1\n    served_model: test\n")
        out=tmp_path/"concurrent"
        subprocess.run([sys.executable,"-m","fteval","run","--config",str(ev),"--models-file",str(models),"--models","live","--out",str(out)],cwd=ROOT,check=True)
        predictions=[json.loads(x) for x in (out/"predictions.jsonl").read_text().splitlines()]
        assert len(predictions)==len((ROOT/"fixtures/cases.jsonl").read_text().splitlines())
        assert all(p["raw"] is not None for p in predictions)
        assert state["count"]==len(predictions)+1
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=2)


def test_judge_cache_credits_identical_request_to_both_models(tmp_path, monkeypatch):
    import httpx
    from fteval.__main__ import clean_row, optional_stages
    case=json.loads((ROOT/"fixtures/cases.jsonl").read_text().splitlines()[0])
    raw=case["messages"][1]["content"]
    score=clean_row(case,{"raw":raw},"",0)
    out=tmp_path/"judge-run"; out.mkdir()
    scores=[{**score,"model":model,"prediction_sha256":"d-"+model} for model in ("one","two")]
    calls=[]
    class Response:
        def raise_for_status(self): pass
        def json(self): return {"choices":[{"message":{"content":'{"acceptable":true,"reason":"ok"}'}}]}
    def fake_post(*args,**kwargs): calls.append((args,kwargs)); return Response()
    monkeypatch.setattr(httpx,"post",fake_post)
    monkeypatch.setenv("JUDGE_TEST_KEY","secret")
    optional_stages(out,{"judge":{"enabled":True,"api_key_env":"JUDGE_TEST_KEY","max_cases":1}}, {},["one","two"],[case],tmp_path/"eval.yaml",scores)
    entries=[json.loads(x) for x in (out/"judge.jsonl").read_text().splitlines()]
    assert len(calls)==1
    assert {r["model"] for r in entries}=={"one","two"}
    assert all(r["edit_acceptability"]==1.0 for r in entries)


def test_truncated_answer_is_reported(tmp_path):
    # A server that stops at the token budget (finish_reason "length") must show up in truncated_rate.
    import http.server, json, subprocess, sys, threading, yaml
    from pathlib import Path
    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            body = json.dumps({"choices": [{"message": {"content": "", "reasoning_content": "x" * 50}, "finish_reason": "length"}], "usage": {"completion_tokens": 10}}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body)
        def log_message(self, *a): pass
    srv = http.server.HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    root = Path(__file__).resolve().parents[1]
    case = json.loads((root / "fixtures" / "cases.jsonl").read_text(encoding="utf-8").splitlines()[0])
    (tmp_path / "cases.jsonl").write_text(json.dumps(case) + "\n", encoding="utf-8")
    (tmp_path / "models.yaml").write_text(yaml.safe_dump({"models": {"m": {"backend": "openai", "base_url": f"http://127.0.0.1:{srv.server_port}/v1", "served_model": "m"}}}))
    (tmp_path / "eval.yaml").write_text(yaml.safe_dump({"dataset": "cases.jsonl", "seeds": [0], "baseline": "m"}))
    subprocess.run([sys.executable, "-m", "fteval", "run", "--config", str(tmp_path / "eval.yaml"), "--models-file", str(tmp_path / "models.yaml"), "--models", "m", "--out", str(tmp_path / "run")], cwd=root, check=True)
    srv.shutdown()
    report = json.loads((tmp_path / "run" / "report.json").read_text())
    assert report["models"]["m"]["slices"]["all"]["truncated_rate"]["mean"] == 1.0
    pred = json.loads((tmp_path / "run" / "predictions.jsonl").read_text().splitlines()[0])
    assert pred["finish_reason"] == "length" and pred["reasoning_chars"] == 50


def test_resume_retries_failed_requests(tmp_path):
    # A request that failed in the first run is sent again on resume and replaces the error.
    import http.server, json, subprocess, sys, threading, yaml
    from pathlib import Path
    state = {"fail": True, "calls": 0}
    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"])); state["calls"] += 1
            if state["fail"]:
                self.send_response(400); self.end_headers(); return
            body = json.dumps({"choices": [{"message": {"content": '{"overall": "approvable", "findings": []}'}, "finish_reason": "stop"}]}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body)
        def log_message(self, *a): pass
    srv = http.server.HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    root = Path(__file__).resolve().parents[1]
    case = json.loads((root / "fixtures" / "cases.jsonl").read_text(encoding="utf-8").splitlines()[0])
    (tmp_path / "cases.jsonl").write_text(json.dumps(case) + "\n", encoding="utf-8")
    (tmp_path / "models.yaml").write_text(yaml.safe_dump({"models": {"m": {"backend": "openai", "base_url": f"http://127.0.0.1:{srv.server_port}/v1", "served_model": "m"}}}))
    (tmp_path / "eval.yaml").write_text(yaml.safe_dump({"dataset": "cases.jsonl", "seeds": [0], "baseline": "m"}))
    cmd = [sys.executable, "-m", "fteval", "run", "--config", str(tmp_path / "eval.yaml"), "--models-file", str(tmp_path / "models.yaml"), "--models", "m", "--out", str(tmp_path / "run")]
    subprocess.run(cmd, cwd=root, check=True)
    state["fail"] = False; before = state["calls"]
    subprocess.run(cmd, cwd=root, check=True)
    assert state["calls"] == before + 1
    subprocess.run(cmd, cwd=root, check=True)  # nothing left to retry
    assert state["calls"] == before + 1
    srv.shutdown()
    report = json.loads((tmp_path / "run" / "report.json").read_text())
    assert report["models"]["m"]["slices"]["all"]["errors"]["mean"] == 0
    assert report["models"]["m"]["slices"]["all"]["parse_rate"]["mean"] == 1.0


def test_judge_prompt_labels_reference_fix_and_routes_provider(tmp_path):
    # The judge must see the faulty text as the problem (not the answer), a deletion spelled out,
    # and the configured OpenRouter provider routing.
    import http.server, json, subprocess, sys, threading, yaml
    from pathlib import Path
    seen = []
    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps({"choices": [{"message": {"content": '{"acceptable": true, "reason": "ok"}'}}]}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body)
        def log_message(self, *a): pass
    srv = http.server.HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    root = Path(__file__).resolve().parents[1]
    prompt = "rules [p-1] a rule\n\n[DOCUMENT]\nThe fund may lend freely."
    gold = {"overall": "not_approvable", "findings": [{"type": "conflict", "clause_id": "c1", "provision_ids": ["p-1"], "explanation": "Lending is forbidden.",
            "edit": {"current_span": "The fund may lend freely.", "replacement_span": ""}, "question": None}]}
    case = {"id": "k1", "country": "US", "slice": "standard", "version_label": "viola_norma",
            "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": json.dumps(gold)}]}
    (tmp_path / "cases.jsonl").write_text(json.dumps(case) + "\n", encoding="utf-8")
    (tmp_path / "p.jsonl").write_text(json.dumps({"case_id": "k1", "seed": None, "raw": json.dumps(gold)}) + "\n", encoding="utf-8")
    (tmp_path / "models.yaml").write_text(yaml.safe_dump({"models": {"m": {"backend": "mock", "mock_predictions": str(tmp_path / "p.jsonl")}}}))
    (tmp_path / "eval.yaml").write_text(yaml.safe_dump({"dataset": "cases.jsonl", "seeds": [0], "baseline": "m", "judge": {
        "enabled": True, "base_url": f"http://127.0.0.1:{srv.server_port}/v1", "api_key_env": "FTEVAL_TEST_JUDGE_KEY",
        "model": "judge/x", "provider": {"only": ["baseten"], "allow_fallbacks": False}, "max_cases": 5}}))
    env = {**__import__("os").environ, "FTEVAL_TEST_JUDGE_KEY": "k"}
    subprocess.run([sys.executable, "-m", "fteval", "run", "--config", str(tmp_path / "eval.yaml"), "--models-file", str(tmp_path / "models.yaml"),
                    "--models", "m", "--out", str(tmp_path / "run")], cwd=root, check=True, env=env)
    srv.shutdown()
    assert len(seen) == 1 and seen[0]["provider"] == {"only": ["baseten"], "allow_fallbacks": False}
    text = seen[0]["messages"][0]["content"]
    assert "Expert reference fix: delete" in text and "faulty wording, not the correct answer" in text and "[p-1]" in text


def test_generation_requests_thinking_off_unless_sampling_overrides(tmp_path):
    # SFT trains "<think></think>{json}"; vLLM's default template would open "<think>\n" instead.
    import http.server, json, subprocess, sys, threading, yaml
    from pathlib import Path
    seen = []
    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps({"choices": [{"message": {"content": '{"overall": "approvable", "findings": []}'}, "finish_reason": "stop"}]}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body)
        def log_message(self, *a): pass
    srv = http.server.HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    root = Path(__file__).resolve().parents[1]
    case = json.loads((root / "fixtures" / "cases.jsonl").read_text(encoding="utf-8").splitlines()[0])
    (tmp_path / "cases.jsonl").write_text(json.dumps(case) + "\n", encoding="utf-8")
    (tmp_path / "models.yaml").write_text(yaml.safe_dump({"models": {"m": {"backend": "openai", "base_url": f"http://127.0.0.1:{srv.server_port}/v1", "served_model": "m"}}}))
    for i, sampling in enumerate([{"temperature": 0.6}, {"temperature": 0.6, "chat_template_kwargs": {"enable_thinking": True}}]):
        (tmp_path / "eval.yaml").write_text(yaml.safe_dump({"dataset": "cases.jsonl", "seeds": [0], "baseline": "m", "sampling": sampling}))
        subprocess.run([sys.executable, "-m", "fteval", "run", "--config", str(tmp_path / "eval.yaml"), "--models-file", str(tmp_path / "models.yaml"), "--models", "m", "--out", str(tmp_path / f"run{i}")], cwd=root, check=True)
    srv.shutdown()
    assert seen[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert seen[1]["chat_template_kwargs"] == {"enable_thinking": True}


def _serve_recording(seen):
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps({"choices": [{"message": {"content": '{"overall": "approvable", "findings": []}'}, "finish_reason": "stop"}]}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body)
        def log_message(self, *a): pass
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _run_fteval(tmp_path, model_spec, sampling, out, expect_ok=True):
    import yaml
    case = json.loads((ROOT / "fixtures" / "cases.jsonl").read_text(encoding="utf-8").splitlines()[0])
    (tmp_path / "cases.jsonl").write_text(json.dumps(case) + "\n", encoding="utf-8")
    (tmp_path / "models.yaml").write_text(yaml.safe_dump({"models": {"m": {"backend": "openai", "served_model": "m", **model_spec}}}))
    (tmp_path / "eval.yaml").write_text(yaml.safe_dump({"dataset": "cases.jsonl", "seeds": [0], "baseline": "m", "sampling": sampling}))
    return subprocess.run([sys.executable, "-m", "fteval", "run", "--config", str(tmp_path / "eval.yaml"), "--models-file", str(tmp_path / "models.yaml"),
                           "--models", "m", "--out", str(out)], cwd=ROOT, check=True, capture_output=True, text=True)


def test_prediction_records_effective_settings_and_mode(tmp_path):
    seen = []; srv = _serve_recording(seen)
    _run_fteval(tmp_path, {"base_url": f"http://127.0.0.1:{srv.server_port}/v1"}, {"temperature": 0.6}, tmp_path / "run")
    srv.shutdown()
    row = json.loads((tmp_path / "run" / "predictions.jsonl").read_text().splitlines()[0])
    assert row["settings"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert row["settings"]["thinking_mode"] == "thinking_off" and row["settings"]["sampling"] == {"temperature": 0.6}
    report = json.loads((tmp_path / "run" / "report.json").read_text())
    assert report["models"]["m"]["thinking_modes"] == ["thinking_off"]


def test_model_entry_can_omit_or_override_chat_template_kwargs(tmp_path):
    seen = []; srv = _serve_recording(seen); url = f"http://127.0.0.1:{srv.server_port}/v1"
    _run_fteval(tmp_path, {"base_url": url, "chat_template_kwargs": None}, {}, tmp_path / "a")
    _run_fteval(tmp_path, {"base_url": url, "chat_template_kwargs": {"reasoning": "low"}}, {"chat_template_kwargs": {"enable_thinking": True}}, tmp_path / "b")
    srv.shutdown()
    assert "chat_template_kwargs" not in seen[0]
    assert seen[1]["chat_template_kwargs"] == {"reasoning": "low"}  # the model entry beats the eval config
    modes = [json.loads((tmp_path / d / "predictions.jsonl").read_text().splitlines()[0])["settings"]["thinking_mode"] for d in "ab"]
    assert modes == ["omitted", "custom"]


# --- round-3 review fixes ---------------------------------------------------
def _cli(tmp_path, models, out, names, check=True):
    return subprocess.run([sys.executable, "-m", "fteval", "run", "--config", str(tmp_path / "eval.yaml"), "--models-file", str(models),
                           "--models", names, "--out", str(out)], cwd=ROOT, capture_output=True, text=True, check=check)


def _write_eval(tmp_path, **config):
    import yaml
    (tmp_path / "cases.jsonl").write_text((ROOT / "fixtures" / "cases.jsonl").read_text().splitlines()[0] + "\n", encoding="utf-8")
    (tmp_path / "eval.yaml").write_text(yaml.safe_dump({"dataset": "cases.jsonl", "seeds": [0], "baseline": "m1", **config}))


def _write_models(tmp_path, url, **extra):
    import yaml
    (tmp_path / "models.yaml").write_text(yaml.safe_dump({"models": {n: {"backend": "openai", "base_url": url, "served_model": n, **extra.get(n, {})} for n in ("m1", "m2")}}))
    return tmp_path / "models.yaml"


def test_a_shadowed_sampling_seed_does_not_force_regeneration(tmp_path):
    # M8: the request seed is the case seed; sampling.seed never reaches the server.
    seen = []; srv = _serve_recording(seen); url = f"http://127.0.0.1:{srv.server_port}/v1"
    models = _write_models(tmp_path, url); out = tmp_path / "run"
    _write_eval(tmp_path, sampling={"seed": 5}); _cli(tmp_path, models, out, "m1")
    _write_eval(tmp_path, sampling={}); _cli(tmp_path, models, out, "m1")
    srv.shutdown()
    assert len(seen) == 1 and seen[0]["seed"] == 0


def _mock_models(tmp_path, names):
    import yaml
    cases = [json.loads(x) for x in (ROOT / "fixtures" / "cases.jsonl").read_text().splitlines()[:1]]
    with (tmp_path / "pred.jsonl").open("w") as f:
        for c in cases:
            for seed in (0, 1): f.write(json.dumps({"case_id": c["id"], "seed": seed, "raw": c["messages"][1]["content"]}) + "\n")
    (tmp_path / "models.yaml").write_text(yaml.safe_dump({"models": {n: {"backend": "mock", "mock_predictions": "pred.jsonl"} for n in names}}))
    return tmp_path / "models.yaml"


def test_judge_verdicts_for_answers_no_longer_current_are_not_aggregated(tmp_path):
    # H5: stale verdicts (primary and second judge) must not enter the partner scores.
    import http.server, yaml
    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            body = json.dumps({"choices": [{"message": {"content": '{"acceptable": true, "reason": "ok"}'}}]}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body)
        def log_message(self, *a): pass
    srv = http.server.HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    prompt = "rules [p-1] a rule\n\n[DOCUMENT]\nThe fund may lend freely."
    gold = {"overall": "not_approvable", "findings": [{"type": "conflict", "clause_id": "c1", "provision_ids": ["p-1"], "explanation": "No lending.",
            "edit": {"current_span": "The fund may lend freely.", "replacement_span": ""}, "question": None}]}
    case = {"id": "k1", "country": "US", "slice": "standard", "version_label": "viola_norma",
            "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": json.dumps(gold)}]}
    (tmp_path / "cases.jsonl").write_text(json.dumps(case) + "\n", encoding="utf-8")
    (tmp_path / "p.jsonl").write_text(json.dumps({"case_id": "k1", "seed": None, "raw": json.dumps(gold)}) + "\n", encoding="utf-8")
    (tmp_path / "models.yaml").write_text(yaml.safe_dump({"models": {"m": {"backend": "mock", "mock_predictions": "p.jsonl"}}}))
    base = f"http://127.0.0.1:{srv.server_port}/v1"
    (tmp_path / "eval.yaml").write_text(yaml.safe_dump({"dataset": "cases.jsonl", "seeds": [0], "baseline": "m", "judge": {
        "enabled": True, "base_url": base, "api_key_env": "FTEVAL_TEST_JUDGE_KEY", "model": "j", "max_cases": 5,
        "second": {"base_url": base, "api_key_env": "FTEVAL_TEST_JUDGE_KEY", "model": "j2"}}}))
    out = tmp_path / "run"; out.mkdir()
    for name in ("judge.jsonl", "judge_second.jsonl"):
        (out / name).write_text(json.dumps({"key": "stale", "model": "m", "edit_acceptability": 0.0}) + "\n")
    env = {**__import__("os").environ, "FTEVAL_TEST_JUDGE_KEY": "k"}
    subprocess.run([sys.executable, "-m", "fteval", "run", "--config", str(tmp_path / "eval.yaml"), "--models-file", str(tmp_path / "models.yaml"),
                    "--models", "m", "--out", str(out)], cwd=ROOT, check=True, env=env)
    srv.shutdown()
    partner = json.loads((out / "report.json").read_text())["models"]["m"]["partner"]
    assert partner["edit_acceptability"] == 1.0 and partner["edit_acceptability_second"] == 1.0
    assert partner["judge_agreement_n"] == 1


def test_a_score_is_bound_to_the_prediction_it_was_made_from(tmp_path):
    # M3: a prediction regenerated without its rescore (killed run) must be scored again on resume, never paired with
    # the old score.
    models = _mock_models(tmp_path, ("m1",)); out = tmp_path / "run"
    _write_eval(tmp_path); _cli(tmp_path, models, out, "m1")
    assert json.loads((out / "report.json").read_text())["models"]["m1"]["slices"]["all"]["parse_rate"]["mean"] == 1.0
    row = json.loads((out / "predictions.jsonl").read_text().splitlines()[0])
    with (out / "predictions.jsonl").open("a") as f: f.write(json.dumps({**row, "raw": "not json"}) + "\n")
    _cli(tmp_path, models, out, "m1")
    assert json.loads((out / "report.json").read_text())["models"]["m1"]["slices"]["all"]["parse_rate"]["mean"] == 0.0
