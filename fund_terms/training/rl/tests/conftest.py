"""Shared fixtures: synthetic cases and a local mock OpenAI-compatible server.

Nothing here imports the modules under test, so a missing module shows up as an
ImportError at collection of the test files, never as a broken fixture.
"""
import json
import math
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

RL_DIR = Path(__file__).resolve().parents[1]
EVAL_DIR = RL_DIR.parents[1] / "eval"
for _p in (str(EVAL_DIR), str(RL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

CONFLICT_SPAN = "alpha beta gamma delta"
MISSING_MARK = "GOLD_ONLY_TOKEN"

# --------------------------------------------------------------------------- cases


def build_prompt(case_id, country="BR", review_date="2024-05-01", extra_doc=""):
    if country == "US":
        ctx, doc, date_label = "[REGULATORY CONTEXT]", "[DOCUMENT]", "Review date"
        version = "[wording applicable at the review date | version: v1]"
    else:
        ctx, doc, date_label = "[CONTEXTO REGULATÓRIO]", "[DOCUMENTO]", "Data de revisão"
        version = "[redação aplicável à data de revisão | versão: v1]"
    parts = [
        "Analyse the document against the rules.",
        ctx,
        "# Ruleset rs-1",
        version,
        "",
        "[r-1] Rule one: the fee must not exceed two percent.",
        "",
        "[r-2] Rule two: the manager must disclose the custodian.",
        "",
        doc,
        f"[c-1] Clause one of {case_id}: {CONFLICT_SPAN} applies to the fee.",
        "",
        "[ X ] Aprovado",
        "",
        f"[c-2] Clause two of {case_id}: nothing else.",
        "",
    ]
    if extra_doc:
        parts += [extra_doc, ""]
    parts.append(f"{date_label}: {review_date}")
    return "\n".join(parts)


def gold_for(kind):
    if kind == "clean":
        return {"overall": "approvable", "findings": []}
    if kind == "conflict":
        return {
            "overall": "not_approvable",
            "findings": [{
                "type": "conflict", "clause_id": "c-1", "document_evidence_ids": ["c-1"],
                "provision_ids": ["r-1"], "explanation": f"fee too high {MISSING_MARK}",
                "edit": {"current_span": CONFLICT_SPAN, "replacement_span": "lower fee"},
                "question": None,
            }],
        }
    if kind == "missing_evidence":
        return {
            "overall": "insufficient_information",
            "findings": [{
                "type": "insufficient_information", "clause_id": "c-2", "document_evidence_ids": [],
                "provision_ids": ["r-2"], "explanation": "custodian not named",
                "edit": None, "question": "Who is the custodian?",
            }],
        }
    raise ValueError(kind)


def make_case(case_id, kind="clean", split="train", country="BR", review_date="2024-05-01", extra_doc=""):
    return {
        "id": case_id, "split": split, "country": country, "review_date": review_date,
        "ruleset_id": "rs-1", "slice": "base", "version_label": "v1",
        "messages": [
            {"role": "user", "content": build_prompt(case_id, country, review_date, extra_doc)},
            {"role": "assistant", "content": json.dumps(gold_for(kind))},
        ],
    }


def make_cases(per_stratum=4):
    cases = []
    for kind in ("clean", "conflict", "missing_evidence"):
        for i in range(per_stratum):
            cases.append(make_case(f"{kind}-{i}", kind))
    cases.append(make_case("val-0", "conflict", split="validation"))
    cases.append(make_case("oot-0", "clean", split="test_oot"))
    cases.append(make_case("us-train-0", "conflict", country="US"))
    return cases


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def tool_reply(rule_id="r-1", found=True):
    if found:
        return json.dumps({"found": True, "id": rule_id, "kind": "rule", "text": "Rule text",
                           "source": "# Ruleset rs-1", "date": "2024-05-01"})
    return json.dumps({"found": False, "id": rule_id, "error": "not_found"})


def history_for(case, rule_id="r-1", found=True):
    """The 3-message prompt a rollout carries, built by hand (no implementation import)."""
    return [
        {"role": "user", "content": case["messages"][0]["content"]},
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "call_1", "type": "function",
            "function": {"name": "lookup", "arguments": json.dumps({"id": rule_id})}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": tool_reply(rule_id, found)},
    ]


def fenced(obj):
    return "```json\n" + json.dumps(obj) + "\n```"


def good_final(case):
    """A final answer identical to the case's gold."""
    return fenced(json.loads(case["messages"][1]["content"]))


def wrong_overall_final():
    return fenced({"overall": "not_approvable", "findings": []})


def make_rollout(case, finals, stratum=None, hit=True):
    return {
        "case_id": case["id"], "stratum": stratum or "clean",
        "prompt": history_for(case), "completions": list(finals),
        "finish_reasons": ["stop"] * len(finals), "lookup_hit": hit, "model": "mock-model",
    }


def wc_row(unscored_row, rewards):
    return {"case_id": unscored_row["case_id"], "prompt": unscored_row["prompt"],
            "completions": unscored_row["completions"], "rewards": list(rewards)}


def finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


# ------------------------------------------------------------------- mock server

FINAL_VARIANTS = [
    lambda: fenced({"overall": "approvable", "findings": []}),
    lambda: fenced({"overall": "not_approvable", "findings": [{
        "type": "conflict", "clause_id": "c-1", "document_evidence_ids": ["c-1"],
        "provision_ids": ["r-1"], "explanation": "e",
        "edit": {"current_span": CONFLICT_SPAN, "replacement_span": "x"}, "question": None}]}),
    lambda: "I cannot decide.",
    lambda: fenced({"overall": "insufficient_information", "findings": [{
        "type": "insufficient_information", "clause_id": "c-2", "document_evidence_ids": [],
        "provision_ids": ["r-2"], "explanation": "e", "edit": None, "question": "q?"}]}),
]


class MockServer:
    def __init__(self):
        self.requests = []
        self.lock = threading.Lock()
        self.counters = {}
        self.httpd = None

    @property
    def base_url(self):
        return f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"

    def lookups(self):
        return [r for r in self.requests if isinstance(r["body"].get("tool_choice"), dict)]

    def finals(self):
        return [r for r in self.requests if r["body"].get("tool_choice") == "none"]


def _make_handler(server):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # silence
            pass

        def _send(self, status, obj):
            data = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            with server.lock:
                server.requests.append({"path": self.path, "headers": dict(self.headers), "body": body})
            if not self.path.rstrip("/").endswith("/chat/completions"):
                return self._send(404, {"error": "not found"})
            user = next((m["content"] for m in body["messages"] if m["role"] == "user"), "")
            if "FAIL_ME" in user:
                return self._send(500, {"error": "boom"})
            tc = body.get("tool_choice")
            if isinstance(tc, dict):
                if "NO_TOOL" in user:
                    msg = {"role": "assistant", "content": "no tool for you"}
                    return self._send(200, {"choices": [{"index": 0, "message": msg, "finish_reason": "stop"}]})
                if "LOOKUP_UNKNOWN" in user:
                    rid = "does-not-exist"
                else:
                    m = re.search(r"\[(r-\d+)\]", user)
                    rid = m.group(1) if m else "r-1"
                msg = {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "call_abc", "type": "function",
                    "function": {"name": "lookup", "arguments": json.dumps({"id": rid})}}]}
                return self._send(200, {"choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls"}]})
            with server.lock:
                k = server.counters.get(user, 0)
                server.counters[user] = k + 1
            content = FINAL_VARIANTS[k % len(FINAL_VARIANTS)]()
            msg = {"role": "assistant", "content": content}
            return self._send(200, {"choices": [{"index": 0, "message": msg, "finish_reason": "stop"}]})

    return Handler


@pytest.fixture
def mock_server():
    server = MockServer()
    server.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(server))
    t = threading.Thread(target=server.httpd.serve_forever, daemon=True)
    t.start()
    yield server
    server.httpd.shutdown()
    server.httpd.server_close()


# ---------------------------------------------------------------------- fixtures


@pytest.fixture
def cases():
    return make_cases()


@pytest.fixture
def cases_path(tmp_path, cases):
    p = tmp_path / "cases.jsonl"
    write_jsonl(p, cases)
    return p


@pytest.fixture
def clean_case():
    return make_case("clean-x", "clean")


@pytest.fixture
def conflict_case():
    return make_case("conflict-x", "conflict")


@pytest.fixture
def missing_case():
    return make_case("missing-x", "missing_evidence")
