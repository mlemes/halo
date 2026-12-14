import hashlib
import http.server
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _fixture(tmp_path):
    case = json.loads((ROOT / "fixtures" / "cases.jsonl").read_text(encoding="utf-8").splitlines()[0])
    data = tmp_path / "test.jsonl"
    data.write_text(json.dumps(case) + "\n", encoding="utf-8")
    sha = hashlib.sha256(data.read_bytes()).hexdigest()
    return case, data, sha


def _server(answer):
    seen = []
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"data": [{"id": "base"}, {"id": "sft"}]}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body)
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps({"choices": [{"message": {"content": answer}, "finish_reason": "stop"}]}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body)
        def log_message(self, *a): pass
    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, seen


def _run(args):
    return subprocess.run([sys.executable, "-m", "fteval", "reproduce", *args], cwd=ROOT, capture_output=True, text=True)


def test_reproduce_scores_against_running_server(tmp_path):
    case, data, sha = _fixture(tmp_path)
    (tmp_path / "cases.txt").write_text(f"# dataset_sha256: {sha}\n{case['id']}\n", encoding="utf-8")
    srv, seen = _server(case["messages"][1]["content"])  # gold answer
    try:
        p = _run(["--name", "base", "--out", str(tmp_path / "run"), "--dataset", str(data), "--cases", str(tmp_path / "cases.txt"),
                  "--seeds", "0,1", "--base-url", f"http://127.0.0.1:{srv.server_port}/v1"])
    finally:
        srv.shutdown()
    assert p.returncode == 0, p.stderr
    assert len(seen) == 2 and {r["seed"] for r in seen} == {0, 1} and seen[0]["model"] == "base"
    report = json.loads((tmp_path / "run" / "report.json").read_text())
    assert report["models"]["base"]["slices"]["all"]["finding_f1_strict"]["mean"] == 1.0


def test_reproduce_refuses_dataset_that_does_not_match_case_file(tmp_path):
    case, data, _ = _fixture(tmp_path)
    (tmp_path / "cases.txt").write_text(f"# dataset_sha256: {'0' * 64}\n{case['id']}\n", encoding="utf-8")
    p = _run(["--out", str(tmp_path / "run"), "--dataset", str(data), "--cases", str(tmp_path / "cases.txt"), "--base-url", "http://127.0.0.1:9/v1"])
    assert p.returncode == 2 and "does not match" in p.stderr


def test_reproduce_adapter_command(tmp_path):
    (tmp_path / "adapter").mkdir(); (tmp_path / "adapter" / "adapter_config.json").write_text('{"r": 32}')
    p = _run(["--name", "sft", "--adapter-path", str(tmp_path / "adapter"), "--out", str(tmp_path / "run"), "--dry-run"])
    assert p.returncode == 0, p.stderr
    assert "--enable-lora --max-lora-rank 32 --lora-modules sft=" in p.stdout and "--reasoning-parser nemotron_v3" in p.stdout
    assert "served model: sft" in p.stdout
    p = _run(["--name", "base", "--adapter-path", str(tmp_path / "adapter"), "--out", str(tmp_path / "run"), "--dry-run"])
    assert p.returncode == 2 and "own --name" in p.stderr


def test_reproduce_all_cases_without_id_file(tmp_path):
    # Fresh items: score every case of a new dataset file, no frozen ID list.
    case, data, _ = _fixture(tmp_path)
    srv, seen = _server(case["messages"][1]["content"])
    try:
        p = _run(["--out", str(tmp_path / "run"), "--dataset", str(data), "--cases", "all", "--seeds", "0",
                  "--base-url", f"http://127.0.0.1:{srv.server_port}/v1"])
    finally:
        srv.shutdown()
    assert p.returncode == 0, p.stderr
    assert len(seen) == 1


def _models_file(tmp_path, entry):
    import yaml
    (tmp_path / "run" / "config").mkdir(parents=True)
    (tmp_path / "run" / "config" / "models.yaml").write_text(yaml.safe_dump({"models": {"base": entry}}))


def _reproduce_base(tmp_path, *extra):
    case, data, _ = _fixture(tmp_path)
    srv, seen = _server(case["messages"][1]["content"])
    try:
        p = _run(["--out", str(tmp_path / "run"), "--dataset", str(data), "--cases", "all", "--seeds", "0",
                  "--base-url", f"http://127.0.0.1:{srv.server_port}/v1", *extra])
    finally:
        srv.shutdown()
    assert p.returncode == 0, p.stderr
    return seen


def test_reproduce_keeps_a_per_model_chat_template_kwargs_override(tmp_path):
    # M7: an existing entry's chat_template_kwargs (null = omit) and other keys survive the rewrite.
    _models_file(tmp_path, {"backend": "openai", "base_url": "x", "served_model": "base", "chat_template_kwargs": None, "api_key_env": "K"})
    seen = _reproduce_base(tmp_path)
    assert "chat_template_kwargs" not in seen[0]
    import yaml
    kept = yaml.safe_load((tmp_path / "run" / "config" / "models.yaml").read_text())["models"]["base"]
    assert kept["api_key_env"] == "K" and "chat_template_kwargs" in kept and kept["chat_template_kwargs"] is None


def test_reproduce_can_omit_chat_template_kwargs_by_option(tmp_path):
    seen = _reproduce_base(tmp_path, "--omit-chat-template-kwargs")
    assert "chat_template_kwargs" not in seen[0]


def test_reproduce_two_calls_into_one_out_then_refuses_a_replaced_adapter(tmp_path):
    # base, then sft, into one --out: one report with both and their comparison. Replacing the adapter files in place and
    # running sft again is refused (exit 2) before anything changes, config files included.
    import yaml
    case, data, _ = _fixture(tmp_path)
    adapter = tmp_path / "adapter"; adapter.mkdir()
    (adapter / "adapter_config.json").write_text('{"r": 8}'); (adapter / "adapter_model.safetensors").write_bytes(b"one")
    srv, seen = _server(case["messages"][1]["content"])
    common = ["--out", str(tmp_path / "run"), "--dataset", str(data), "--cases", "all", "--seeds", "0", "--base-url", f"http://127.0.0.1:{srv.server_port}/v1"]
    try:
        assert _run(["--name", "base", *common]).returncode == 0
        assert _run(["--name", "sft", "--adapter-path", str(adapter), *common]).returncode == 0
        report = json.loads((tmp_path / "run" / "report.json").read_text())
        assert set(report["models"]) == {"base", "sft"} and "finding_f1_strict" in report["comparisons"]["sft"]
        n = len(seen); before = {p.name: p.read_bytes() for p in (tmp_path / "run").rglob("*") if p.is_file()}
        (adapter / "adapter_model.safetensors").write_bytes(b"two")
        p = _run(["--name", "sft", "--adapter-path", str(adapter), "--adapter-revision", "r2", *common])
        assert p.returncode == 2 and "--out" in p.stderr and "model sft" in p.stderr
        assert len(seen) == n and {p.name: p.read_bytes() for p in (tmp_path / "run").rglob("*") if p.is_file()} == before
    finally:
        srv.shutdown()


# --- round-6 review fixes ---------------------------------------------------
def test_the_readiness_probe_sends_the_same_authorization_as_the_requests(tmp_path):
    import yaml
    case, data, sha = _fixture(tmp_path)
    (tmp_path / "cases.txt").write_text(f"# dataset_sha256: {sha}\n{case['id']}\n", encoding="utf-8")
    gets = []
    posts = []
    template = "{% for m in messages %}" + "x" * 5000 + "{% endfor %}"

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            gets.append(self.headers.get("Authorization"))
            ok = self.headers.get("Authorization") == "Bearer s3cret"
            self.send_response(200 if ok else 401); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(b'{"data": [{"id": "base"}]}')
        def do_POST(self):
            posts.append(self.headers.get("Authorization"))
            self.rfile.read(int(self.headers["Content-Length"]))
            body = json.dumps({"choices": [{"message": {"content": case["messages"][1]["content"]}, "finish_reason": "stop"}]}).encode()
            self.send_response(200 if posts[-1] == "Bearer s3cret" else 401); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body)
        def log_message(self, *a): pass
    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    cfg = tmp_path / "run" / "config"; cfg.mkdir(parents=True)
    (cfg / "models.yaml").write_text(yaml.safe_dump({"models": {"base": {"api_key_env": "FTEVAL_TEST_KEY"}}}))
    try:
        p = subprocess.run([sys.executable, "-m", "fteval", "reproduce", "--out", str(tmp_path / "run"), "--dataset", str(data), "--cases", str(tmp_path / "cases.txt"),
                            "--seeds", "0", "--base-url", f"http://127.0.0.1:{srv.server_port}/v1", "--ready-timeout", "6",
                            f"--extra-vllm-args=--chat-template '{template}'"],
                           cwd=ROOT, capture_output=True, text=True, env={**os.environ, "FTEVAL_TEST_KEY": "s3cret"})
    finally:
        srv.shutdown()
    assert p.returncode == 0, p.stderr
    assert gets == posts == ["Bearer s3cret"]
    manifest = json.loads((tmp_path / "run" / "manifest.json").read_text())
    assert manifest["model_identities"]["base"]["chat_template_sha256"] == hashlib.sha256(template.encode()).hexdigest()


def test_an_inline_chat_template_too_long_for_a_path_is_hashed_as_text():
    import fteval.reproduce as reproduce
    from fteval.__main__ import chat_template_sha256
    long = "{% for m in messages %}" + "x" * 5000 + "{% endfor %}"
    assert reproduce.extra_args_identity(f"--chat-template '{long}'")["chat_template"] == long
    assert chat_template_sha256(long) == hashlib.sha256(long.encode()).hexdigest()
