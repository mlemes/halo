"""Cross-check the SEC Rule 23c-3 text used by the U.S. cases against the
free Firecrawl Government Index.

The check asks the index for pages that cite 17 CFR 270.23c-3, takes the first
page whose ``citedAs`` names our citation, and verifies that the snippets the
index returns still appear in the rules text this pipeline uses.  The same
response also lists related SEC rulemaking pages (proposed/final) so a wording
change can be spotted before the dataset is regenerated.  Nothing is changed
here: the report is evidence for a human review.

Run:
  python3 -m casegen.govcheck

The request needs no token.  If FIRECRAWL_API_KEY is set it is sent as a
Bearer token, and its value is never written to the report or the terminal.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

from . import common

URL = "https://api.firecrawl.dev/v2/search/gov"
DEFAULT_CITATION = "us:cfr:17:270.23c-3"
DEFAULT_QUERY = "repurchase offers by closed-end companies periodic interval"
DEFAULT_CITES = "17 CFR 270.23c-3"
FRAGMENT_SEPARATOR = "\u2026"  # "…" between snippets
MIN_FRAGMENT_CHARS = 40


def build_request(query: str, cites, k: int) -> dict:
    """Build the Government Index request body."""
    if isinstance(cites, str):
        cites = [cites]
    return {"query": query, "k": k, "sources": ["gov"], "cites": [str(c) for c in cites]}


def _collapse(text: str) -> str:
    return " ".join(str(text or "").split())


# Typographic variants the index and the local Markdown may render differently.
_PUNCT = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
                        "\u2013": "-", "\u2014": "-", "\u2011": "-", "\u00a0": " "})
# Provision markers the casegen ruleset Markdown puts before each paragraph, e.g. "[sec-23c-3-b-1]".
_MARKER = re.compile(r"\[sec-[^\]\s]*\]")


def _comparable(text: str) -> str:
    return _collapse(_MARKER.sub(" ", str(text or "")).translate(_PUNCT))


def _utc_date(epoch_ms) -> str | None:
    if not isinstance(epoch_ms, (int, float)) or isinstance(epoch_ms, bool):
        return None
    return datetime.fromtimestamp(epoch_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")


def _host(url: str) -> str:
    try:
        return (urllib.parse.urlparse(str(url or "")).hostname or "").lower()
    except ValueError:
        return ""


def _stage(url: str) -> str:
    url = str(url or "")
    if "/proposed/" in url:
        return "proposed"
    if "/final/" in url:
        return "final"
    return "other"


def _gov_items(response: dict) -> list[dict]:
    data = (response or {}).get("data") or {}
    items = data.get("gov") or []
    return [item for item in items if isinstance(item, dict)]


def analyze(response: dict, rule_text: str, citation: str = DEFAULT_CITATION) -> dict:
    """Summarise one index response against the local rule text."""
    items = _gov_items(response)

    rule_item = None
    for item in items:
        if citation in (item.get("citedAs") or []):
            rule_item = item
            break

    rule_result = None
    checked = found = 0
    if rule_item is not None:
        rule_result = {
            "url": rule_item.get("url"),
            "title": rule_item.get("title"),
            "updated_at": _utc_date(rule_item.get("updatedAt")),
        }
        collapsed_rule = _comparable(rule_text)
        fragments = [
            fragment
            for fragment in (_comparable(part) for part in str(rule_item.get("description") or "").split(FRAGMENT_SEPARATOR))
            if len(fragment) >= MIN_FRAGMENT_CHARS
        ]
        checked = len(fragments)
        found = sum(1 for fragment in fragments if fragment in collapsed_rule)

    rulemaking = []
    for item in items:
        if item is rule_item:
            continue
        if citation not in (item.get("cites") or []):
            continue
        url = item.get("url")
        host = _host(url)
        if host != "sec.gov" and not host.endswith(".sec.gov"):
            continue
        rulemaking.append({"url": url, "title": item.get("title"), "stage": _stage(url)})

    return {
        "rule_result": rule_result,
        "snippet_fragments_checked": checked,
        "snippet_fragments_found": found,
        "rulemaking": rulemaking,
    }


def http_client(body: dict, timeout: float = 60.0) -> dict:
    """One blocking POST to the Government Index.  Never prints the key."""
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    key = os.environ.get("FIRECRAWL_API_KEY")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(
        URL,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as error:
        raise SystemExit(error.code) from None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _parse_cites(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def main(argv=None, client=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rule-text", default=str(common.rules_dir() / f"{common.US_RULESET}.md"))
    parser.add_argument("--out", default=str(common.out_dir() / "govcheck" / "sec-23c-3.json"))
    parser.add_argument("--query", default=DEFAULT_QUERY)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--cites", default=DEFAULT_CITES)
    args = parser.parse_args(argv)

    rule_text_path = args.rule_text
    try:
        with open(rule_text_path, encoding="utf-8") as handle:
            rule_text = handle.read()
    except FileNotFoundError:
        raise SystemExit(f"missing {rule_text_path}; run `python3 -m casegen.rules` first") from None

    request = build_request(args.query, _parse_cites(args.cites), args.k)
    response = (client or http_client)(request)
    analysis = analyze(response, rule_text)

    report = {
        "retrieved_at": _now(),
        "request": request,
        "response": response,
        "response_sha256": common.sha256_json(response),
        "rule_text_path": str(rule_text_path),
        "rule_text_sha256": common.sha256_text(rule_text),
        "analysis": analysis,
    }
    common.write_json(args.out, report)

    result = analysis["rule_result"]
    if result is None:
        print("rule result: not found")
    else:
        print(f"rule result: {result['url']} (updated {result['updated_at']})")
    print(
        f"fragments found: {analysis['snippet_fragments_found']}/"
        f"{analysis['snippet_fragments_checked']}"
    )
    print(f"rulemaking pages: {len(analysis['rulemaking'])}")
    print(f"wrote {args.out}")

    ok = (
        result is not None
        and analysis["snippet_fragments_found"] == analysis["snippet_fragments_checked"]
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
