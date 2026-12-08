"""Focused tests for the Firecrawl Government Index cross-check.

Run:  python3 -m pytest -q tests/test_govcheck_helpers.py

Every test uses a fake client or a patched ``urlopen``; no test touches the
network and no test needs FIRECRAWL_API_KEY.
"""

from __future__ import annotations

import json
import urllib.error

import pytest

from casegen import common, govcheck

CITATION = "us:cfr:17:270.23c-3"
SECRET = "fc-secret-value-should-never-be-written"

FRAGMENT_ONE = "A closed-end company may make repurchase offers at periodic intervals."
FRAGMENT_TWO = "The repurchase offer amount must be at least five percent of outstanding shares."
FRAGMENT_SHORT = "too short to check"
FRAGMENT_MISSING = "This sentence is not present in the local rule text at all."

RULE_TEXT = (
    "Paragraph (a)\n"
    "   A closed-end company may make repurchase offers at   periodic intervals.\n"
    "Paragraph (b) The repurchase offer amount must be at least five percent of outstanding shares.\n"
)

UPDATED_MS = 1735689600000  # 2025-01-01T00:00:00Z


def _response(description: str = "", rule_item: bool = True) -> dict:
    gov = [
        {
            "url": "https://www.sec.gov/rules/final/2020/ic-33845.htm",
            "title": "Repurchase Offers by Closed-End Companies",
            "description": description,
            "cites": ["17 CFR 270.23c-3"],
            "citedAs": [CITATION, "17 CFR 270.23c-3"] if rule_item else ["17 CFR 270.23c-3"],
            "updatedAt": UPDATED_MS,
        },
        {
            "url": "https://www.sec.gov/rules/proposed/2024/ic-12345.pdf",
            "title": "Proposed repurchase offer amendments",
            "description": "unrelated",
            "cites": [CITATION],
            "citedAs": None,
            "updatedAt": UPDATED_MS,
        },
        {
            "url": "https://www.sec.gov/rules/final/2023/ic-67890.htm",
            "title": "Final repurchase offer amendments",
            "description": "unrelated",
            "cites": [CITATION],
            "citedAs": [],
            "updatedAt": UPDATED_MS,
        },
        {
            "url": "https://example.com/proposed/not-sec",
            "title": "Mirror site",
            "description": "unrelated",
            "cites": [CITATION],
            "citedAs": [],
            "updatedAt": UPDATED_MS,
        },
        {
            "url": "https://www.sec.gov/news/press-release/2024-1",
            "title": "Unrelated SEC release",
            "description": "unrelated",
            "cites": ["17 CFR 270.20"],
            "citedAs": [],
            "updatedAt": UPDATED_MS,
        },
    ]
    return {"success": True, "data": {"gov": gov}}


def test_build_request_shape_and_string_cites():
    assert govcheck.build_request("query", "17 CFR 270.23c-3", 10) == {
        "query": "query",
        "k": 10,
        "sources": ["gov"],
        "cites": ["17 CFR 270.23c-3"],
    }
    assert govcheck.build_request("q", ["a", "b"], 3)["cites"] == ["a", "b"]


def test_analyze_finds_fragments_and_rulemaking():
    description = f"  {FRAGMENT_ONE}  \u2026\n{FRAGMENT_TWO}\u2026 {FRAGMENT_SHORT} "
    analysis = govcheck.analyze(_response(description), RULE_TEXT)

    assert analysis["rule_result"] == {
        "url": "https://www.sec.gov/rules/final/2020/ic-33845.htm",
        "title": "Repurchase Offers by Closed-End Companies",
        "updated_at": "2025-01-01",
    }
    # The short snippet is dropped; both long snippets survive whitespace collapse.
    assert analysis["snippet_fragments_checked"] == 2
    assert analysis["snippet_fragments_found"] == 2
    assert analysis["rulemaking"] == [
        {
            "url": "https://www.sec.gov/rules/proposed/2024/ic-12345.pdf",
            "title": "Proposed repurchase offer amendments",
            "stage": "proposed",
        },
        {
            "url": "https://www.sec.gov/rules/final/2023/ic-67890.htm",
            "title": "Final repurchase offer amendments",
            "stage": "final",
        },
    ]


def test_analyze_reports_missing_fragment():
    description = f"{FRAGMENT_ONE}\u2026{FRAGMENT_MISSING}"
    analysis = govcheck.analyze(_response(description), RULE_TEXT)
    assert analysis["snippet_fragments_checked"] == 2
    assert analysis["snippet_fragments_found"] == 1


def test_analyze_without_rule_result_keeps_rulemaking():
    analysis = govcheck.analyze(_response(FRAGMENT_ONE, rule_item=False), RULE_TEXT)
    assert analysis["rule_result"] is None
    assert analysis["snippet_fragments_checked"] == 0
    assert analysis["snippet_fragments_found"] == 0
    assert [item["stage"] for item in analysis["rulemaking"]] == ["proposed", "final"]


def test_main_writes_report_and_keeps_key_out(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FIRECRAWL_API_KEY", SECRET)
    rules = tmp_path / "rules.md"
    rules.write_text(RULE_TEXT, encoding="utf-8")
    out = tmp_path / "govcheck" / "report.json"
    calls = []

    def fake_client(body):
        calls.append(body)
        return _response(f"{FRAGMENT_ONE}\u2026{FRAGMENT_TWO}")

    rc = govcheck.main(["--rule-text", str(rules), "--out", str(out)], client=fake_client)

    assert rc == 0
    assert calls == [
        {
            "query": govcheck.DEFAULT_QUERY,
            "k": 10,
            "sources": ["gov"],
            "cites": ["17 CFR 270.23c-3"],
        }
    ]
    report = json.loads(out.read_text(encoding="utf-8"))
    assert set(report) == {
        "retrieved_at",
        "request",
        "response",
        "response_sha256",
        "rule_text_path",
        "rule_text_sha256",
        "analysis",
    }
    assert report["request"] == calls[0]
    assert report["response"] == _response(f"{FRAGMENT_ONE}\u2026{FRAGMENT_TWO}")
    assert report["response_sha256"] == common.sha256_json(report["response"])
    assert report["rule_text_path"] == str(rules)
    assert report["rule_text_sha256"] == common.sha256_text(RULE_TEXT)
    assert report["analysis"]["snippet_fragments_found"] == 2
    assert report["retrieved_at"].endswith("+00:00")

    assert SECRET not in out.read_text(encoding="utf-8")
    assert SECRET not in capsys.readouterr().out


def test_main_zero_fragments_still_succeeds(tmp_path):
    rules = tmp_path / "rules.md"
    rules.write_text(RULE_TEXT, encoding="utf-8")
    out = tmp_path / "report.json"

    rc = govcheck.main(
        ["--rule-text", str(rules), "--out", str(out)],
        client=lambda body: _response(FRAGMENT_SHORT),
    )

    assert rc == 0
    analysis = json.loads(out.read_text(encoding="utf-8"))["analysis"]
    assert analysis["snippet_fragments_checked"] == 0
    assert analysis["snippet_fragments_found"] == 0


def test_main_returns_one_without_rule_result_or_on_mismatch(tmp_path):
    rules = tmp_path / "rules.md"
    rules.write_text(RULE_TEXT, encoding="utf-8")

    missing = tmp_path / "missing.json"
    empty = {"success": True, "data": {"gov": []}}
    assert govcheck.main(
        ["--rule-text", str(rules), "--out", str(missing)], client=lambda body: empty
    ) == 1
    assert json.loads(missing.read_text(encoding="utf-8"))["analysis"]["rule_result"] is None

    mismatch = tmp_path / "mismatch.json"
    assert govcheck.main(
        ["--rule-text", str(rules), "--out", str(mismatch)],
        client=lambda body: _response(f"{FRAGMENT_ONE}\u2026{FRAGMENT_MISSING}"),
    ) == 1


def test_main_parses_query_k_and_cites(tmp_path):
    rules = tmp_path / "rules.md"
    rules.write_text(RULE_TEXT, encoding="utf-8")
    out = tmp_path / "report.json"
    calls = []

    def fake_client(body):
        calls.append(body)
        return _response(f"{FRAGMENT_ONE}")

    rc = govcheck.main(
        [
            "--rule-text",
            str(rules),
            "--out",
            str(out),
            "--query",
            "custom query",
            "--k",
            "4",
            "--cites",
            "17 CFR 270.23c-3, us:cfr:17:270.23c-3",
        ],
        client=fake_client,
    )

    assert rc == 0
    assert calls == [
        {
            "query": "custom query",
            "k": 4,
            "sources": ["gov"],
            "cites": ["17 CFR 270.23c-3", "us:cfr:17:270.23c-3"],
        }
    ]


class _FakeHTTPResponse:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return json.dumps({"success": True, "data": {"gov": []}}).encode("utf-8")


def test_http_client_sends_bearer_only_with_key(monkeypatch):
    seen = []

    def fake_urlopen(request, timeout=None):
        seen.append((request, timeout))
        return _FakeHTTPResponse()

    monkeypatch.setattr(govcheck.urllib.request, "urlopen", fake_urlopen)

    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    assert govcheck.http_client({"query": "q"})["success"] is True
    assert seen[-1][0].get_header("Authorization") is None
    assert json.loads(seen[-1][0].data.decode("utf-8")) == {"query": "q"}

    monkeypatch.setenv("FIRECRAWL_API_KEY", SECRET)
    govcheck.http_client({"query": "q"})
    assert seen[-1][0].get_header("Authorization") == f"Bearer {SECRET}"


def test_http_client_raises_system_exit_with_status(monkeypatch):
    def fake_urlopen(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, 503, "unavailable", None, None)

    monkeypatch.setattr(govcheck.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(SystemExit) as excinfo:
        govcheck.http_client({"query": "q"})
    assert excinfo.value.code == 503


def test_typographic_punctuation_and_markers_do_not_cause_mismatch():
    from casegen import govcheck
    rule = "[sec-23c-3-b] (b) Periodic repurchase offers. A company's \"fund\" - see\n\n[sec-23c-3-b-1] (1) The company shall repurchase stock at net asset value."
    snippet = "… (b) Periodic repurchase offers. A company’s “fund” – see (1) The company shall repurchase stock at net asset value. …"
    response = {"data": {"gov": [{"url": "https://www.ecfr.gov/x", "title": "t", "description": snippet,
                                  "citedAs": ["us:cfr:17:270.23c-3"], "updatedAt": 0}]}}
    result = govcheck.analyze(response, rule)
    assert result["snippet_fragments_checked"] == 1
    assert result["snippet_fragments_found"] == 1


def test_lookalike_sec_host_is_not_rulemaking():
    from casegen import govcheck
    cite = ["us:cfr:17:270.23c-3"]
    response = {"data": {"gov": [
        {"url": "https://notsec.gov/rules/proposed/x.pdf", "title": "fake", "cites": cite},
        {"url": "https://www.sec.gov/rules/final/y.pdf", "title": "real", "cites": cite},
        {"url": "https://sec.gov/files/rules/proposed/z.pdf", "title": "bare", "cites": cite},
    ]}}
    titles = [r["title"] for r in govcheck.analyze(response, "")["rulemaking"]]
    assert titles == ["real", "bare"]
