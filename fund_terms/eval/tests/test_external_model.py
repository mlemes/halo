"""Offline contract tests for `fteval reproduce --base-url` (external server). Local stub servers only."""

import http.server
import json
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _data(tmp_path):
    prompt = "rules [p-1] a rule\n\n[DOCUMENT]\nThe fund may lend freely."
    gold = {
        "overall": "not_approvable",
        "findings": [
            {
                "type": "conflict",
                "clause_id": "c1",
                "provision_ids": ["p-1"],
                "explanation": "Lending is forbidden.",
                "edit": {"current_span": "The fund may lend freely.", "replacement_span": ""},
                "question": None,
            }
        ],
    }
    case = {
        "id": "k1",
        "country": "US",
        "slice": "standard",
        "version_label": "viola_norma",
        "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": json.dumps(gold)}],
    }
    data = tmp_path / "test.jsonl"
    data.write_text(json.dumps(case) + "\n", encoding="utf-8")
    return case, data


def _server(listed, post_status=200, post_error=None, answer="x"):
    seen = []

    class H(http.server.BaseHTTPRequestHandler):
        def _send(self, status, obj):
            body = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(200, {"data": [{"id": m} for m in listed]})

        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            if post_status != 200:
                return self._send(post_status, {"error": post_error or {"message": "error"}})
            self._send(200, {"choices": [{"message": {"content": answer}, "finish_reason": "stop"}]})

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, seen


def _run(args):
    return subprocess.run(
        [sys.executable, "-m", "fteval", "reproduce", *args], cwd=ROOT, capture_output=True, text=True, timeout=120
    )


def _common(tmp_path, data, url):
    return [
        "--out",
        str(tmp_path / "run"),
        "--dataset",
        str(data),
        "--cases",
        "all",
        "--seeds",
        "0",
        "--ready-timeout",
        "2",
        "--base-url",
        url,
    ]


def test_dry_run_external_url_named_version_requests_its_own_alias(tmp_path):
    _, data = _data(tmp_path)
    p = _run(["--name", "v6-b", "--dry-run", *_common(tmp_path, data, "http://127.0.0.1:9/v1")])
    assert p.returncode == 0, p.stderr
    assert "served model: v6-b" in p.stdout


def test_dry_run_external_url_base_still_requests_base(tmp_path):
    _, data = _data(tmp_path)
    p = _run(["--name", "base", "--dry-run", *_common(tmp_path, data, "http://127.0.0.1:9/v1")])
    assert p.returncode == 0, p.stderr
    assert "served model: base" in p.stdout


def test_dry_run_explicit_served_model_is_honoured(tmp_path):
    _, data = _data(tmp_path)
    p = _run(
        [
            "--name",
            "v6-b",
            "--served-model",
            "custom-alias",
            "--dry-run",
            *_common(tmp_path, data, "http://127.0.0.1:9/v1"),
        ]
    )
    assert p.returncode == 0, p.stderr
    assert "served model: custom-alias" in p.stdout


def test_models_listing_only_base_rejects_v6b_run_before_scoring(tmp_path):
    _, data = _data(tmp_path)
    srv, seen = _server(["base"])
    try:
        p = _run(["--name", "v6-b", *_common(tmp_path, data, f"http://127.0.0.1:{srv.server_port}/v1")])
    finally:
        srv.shutdown()
    assert p.returncode != 0, p.stdout
    assert seen == [], "no scoring request may be sent when the served alias is not listed"


def test_models_listing_the_alias_scores_with_that_alias(tmp_path):
    _, data = _data(tmp_path)
    srv, seen = _server(["v6-b"])
    try:
        p = _run(["--name", "v6-b", *_common(tmp_path, data, f"http://127.0.0.1:{srv.server_port}/v1")])
    finally:
        srv.shutdown()
    assert p.returncode == 0, p.stderr
    assert seen and {b["model"] for b in seen} == {"v6-b"}


def test_unknown_model_http_error_during_scoring_fails_the_run(tmp_path):
    _, data = _data(tmp_path)
    err = {"message": "The model `v6-b` does not exist.", "type": "NotFoundError", "code": "model_not_found"}
    srv, seen = _server(["v6-b"], post_status=404, post_error=err)  # listed, then refused at request time
    try:
        p = _run(
            [
                "--name",
                "v6-b",
                "--served-model",
                "v6-b",
                *_common(tmp_path, data, f"http://127.0.0.1:{srv.server_port}/v1"),
            ]
        )
    finally:
        srv.shutdown()
    assert seen, "scoring must have been attempted"
    assert p.returncode != 0, "an unknown-model 404 must fail, not become a scored error row\n" + p.stdout


def test_other_client_errors_remain_scored_errors(tmp_path):
    _, data = _data(tmp_path)
    err = {"message": "maximum context length exceeded", "type": "BadRequestError", "code": "context_length_exceeded"}
    srv, seen = _server(["base"], post_status=400, post_error=err)
    try:
        p = _run(["--name", "base", *_common(tmp_path, data, f"http://127.0.0.1:{srv.server_port}/v1")])
    finally:
        srv.shutdown()
    assert p.returncode == 0, p.stderr
    assert seen


def test_competition_checkpoints_resolve_repo_revision_and_alias_together(tmp_path):
    for name, repo, revision in (
        ("v6-b", "gambitech/ft-nemotron-rl-v6-b", "5fe33dea4e156645770933c875bbdc390f5dbcfe"),
        ("base", "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"),
    ):
        args = ["--checkpoint", name, "--dry-run", "--out", str(tmp_path)]
        p = _run(args)
        assert p.returncode == 0, p.stderr
        assert f"serve {repo} --revision {revision}" in p.stdout
        assert f"--served-model-name {name}" in p.stdout
        assert _run([*args, "--model", "other/wrong"]).returncode != 0
        assert _run([*args, "--revision", "wrong"]).returncode != 0
