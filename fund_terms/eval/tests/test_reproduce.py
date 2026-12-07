import hashlib
import http.server
import json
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
            body = json.dumps({"data": [{"id": "base"}]}).encode()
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
