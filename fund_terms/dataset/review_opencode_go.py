"""Quota-only OpenCode Go System One client with durable replay receipts."""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
from pathlib import Path
import json
import os
import sqlite3
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from review_pdf_evidence import MODEL, canonical, digest

ORIGIN = "https://opencode.ai/inference/go"
DECISIONS = ORIGIN + "/systemone/v1/systemone"
MAX_SOURCES = 30
MAX_ALLOWANCE = Decimal("3.00")
# Official Gemini Decision quota is at list price. Reserve more than its entire
# advertised 262,144-token context at $0.10/M input, with zero output price.
RESERVE = Decimal("0.03")
PROVIDER = "opencode-go"
MODEL_IDS = {MODEL, "google/gemini-decision-1"}
IDENTITY_FIELDS = ("revision", "source_sha256", "physical_page", "draft_sha256", "image_sha256")


class ReviewError(ValueError):
    """A Go request cannot safely start, resume, or qualify."""


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def credential() -> str | None:
    value = os.environ.get("OPENCODE_GO_API_KEY")
    if value:
        return value
    home = Path.home()
    # Read the exact Go entry. Never reuse a Console/Zen or other provider entry.
    stores = (Path(os.environ.get("XDG_DATA_HOME", home / ".local/share")) / "opencode/auth.json",
              home / ".pi/agent/auth.json")
    for store in stores:
        if not store.is_file():
            continue
        try:
            entry = json.loads(store.read_bytes()).get("opencode-go", {})
        except (OSError, ValueError, AttributeError):
            continue
        if (isinstance(entry, dict) and entry.get("type") in ("api", "api_key")
                and isinstance(entry.get("key"), str) and entry["key"]):
            return entry["key"]
    return None


def get_json(path: str, token: str, *, body: bytes | None = None, opener=None) -> bytes:
    send = opener or build_opener(NoRedirect()).open
    request = Request(path, data=body, headers={
        "Authorization": "Bearer " + token, "Accept": "application/json",
        "Content-Type": "application/json", "User-Agent": "FundTermsSourceFidelity/1.0",
    })
    try:
        with send(request, timeout=55) as response:
            content = response.read(1_000_001)
            if len(content) > 1_000_000:
                raise ReviewError("provider response exceeded the audit bound")
            return content
    except HTTPError as exc:
        raise ReviewError(f"OpenCode Go returned HTTP {exc.code}") from None
    except (URLError, OSError) as exc:
        raise ReviewError(f"OpenCode Go transport stopped: {type(exc).__name__}") from None


def quota(token: str, *, allowance: Decimal = RESERVE, opener=None) -> None:
    # Go Decision list-price allowance starts at $10 per month. Use the
    # smallest plan and the published 20% rolling and 50% weekly windows.
    minimum = {"rolling": Decimal("2"), "weekly": Decimal("5"), "monthly": Decimal("10")}
    try:
        meters = json.loads(get_json(ORIGIN + "/v1/usage", token, opener=opener))["usage"]
        if set(meters) != set(minimum):
            raise ValueError
        for window, meter in meters.items():
            if meter.get("status") != "ok" or type(meter.get("percent")) is not int or not 0 <= meter["percent"] < 100:
                raise ReviewError("OpenCode Go quota is exhausted or unavailable")
            # Discard another percentage point to cover meter rounding, then
            # reserve for the full largest possible request before submitting.
            if minimum[window] * Decimal(99 - meter["percent"]) / 100 < allowance:
                raise ReviewError("OpenCode Go included quota cannot cover the bounded request")
    except (KeyError, TypeError, AttributeError, json.JSONDecodeError, ValueError) as exc:
        if isinstance(exc, ReviewError):
            raise
        raise ReviewError("OpenCode Go quota could not be authenticated") from None


def model_contract() -> dict:
    token = credential()
    if not token:
        raise ReviewError("OpenCode Go-specific credential unavailable")
    try:
        data = json.loads(get_json(ORIGIN + "/v1/models", token))["data"]
        model, = [row for row in data if row.get("id") == MODEL]
        limits = model["go"]["monthly_usage"]
        price = model["cost"]["text"]
        api = model["api"]["systemone"]
        modalities = model["modalities"]
        if (model["canonical_id"] != "google/gemini-decision-1" or model["type"] != "decision"
                or api["base_url"] + "/systemone" != DECISIONS or api["compatibility"]["media_input"] != "state"
                or "image/png" not in modalities["input"] or "decision" not in modalities["output"]
                or model["go"]["training"] is not False or not limits
                or not all(type(limit) in (int, float) and limit >= 10 for limit in limits.values())
                or not 0 < model["limit"]["context"] <= 262_144
                or not 0 <= price["input"]["price"] <= .10 or price["output"]["price"] != 0):
            raise ValueError
        return model
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        if isinstance(exc, ReviewError):
            raise
        raise ReviewError("Go vision model capabilities or quota price did not match the approved contract") from None


def billing(receipt: dict) -> Decimal:
    if receipt.get("model") not in MODEL_IDS:
        raise ReviewError("Go Decision response returned a different model")
    try:
        usage = receipt["usage"]
        billed = usage["opencode"]
        allowance = Decimal(str(billed["allowance"]))
        cost = Decimal(str(usage["cost"]))
        plan = billed["billing_source"]
    except (KeyError, TypeError, AttributeError, InvalidOperation):
        raise ReviewError("Go Decision response omitted verifiable quota accounting") from None
    if plan not in {"go", "go-plus", "go-teams"} or not cost.is_finite() or cost != 0:
        raise ReviewError("provider response did not identify zero-charge Go usage")
    if not allowance.is_finite() or not 0 <= allowance <= RESERVE:
        raise ReviewError("Go Decision quota use exceeded its reservation")
    return allowance


def request_identity(evidence: dict, request_bytes: bytes) -> tuple[dict, str]:
    identity = {key: evidence[key] for key in IDENTITY_FIELDS}
    key = digest(canonical({"identity": identity, "payload_sha256": digest(request_bytes)}))
    return identity, key


class Ledger:
    def __init__(self, directory: Path):
        if directory.is_symlink():
            raise ReviewError("proof ledger root must be a real directory")
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if directory.stat().st_mode & 0o077:
            raise ReviewError("proof ledger directory must be private")
        self.path = directory / "go-review.sqlite3"
        if self.path.is_symlink():
            raise ReviewError("proof ledger database must be a real file")
        with self._connect() as connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS response(
                request_sha256 TEXT PRIMARY KEY, source_sha256 TEXT NOT NULL, physical_page INTEGER NOT NULL,
                reserved TEXT NOT NULL, reply BLOB, response_sha256 TEXT, charged_quota TEXT,
                UNIQUE(source_sha256, physical_page)
            )""")
        os.chmod(self.path, 0o600)

    def _connect(self):
        return sqlite3.connect(self.path, timeout=10)

    @staticmethod
    def replay(path: Path, evidence: dict, payload: dict) -> dict:
        if path.is_symlink() or not path.is_file() or path.stat().st_mode & 0o077:
            raise ReviewError("Go receipt ledger is absent or lacks private permissions")
        identity, key = request_identity(evidence, canonical(payload))
        try:
            with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as connection:
                cached = connection.execute(
                    "SELECT reply,response_sha256,charged_quota,source_sha256 FROM response WHERE request_sha256=?",
                    (key,),
                ).fetchone()
        except sqlite3.Error as exc:
            raise ReviewError("Go receipt ledger could not be read") from exc
        if not cached or cached[3] != identity["source_sha256"]:
            raise ReviewError("no Go receipt for the exact source, page and draft")
        detail, raw_checksum, accounted, _ = cached
        if detail is None or accounted is None or digest(detail) != raw_checksum:
            raise ReviewError("prior attempt is unresolved or its receipt has changed")
        response = json.loads(detail)
        if billing(response) != Decimal(accounted):
            raise ReviewError("prior receipt quota accounting has changed")
        return {"identity": identity, "provider": PROVIDER, "request_sha256": key,
                "response_sha256": digest(canonical(response)), "provider_reply_sha256": raw_checksum,
                "response": response}

    def review(self, evidence: dict, payload: dict, *, quota_only: bool = False, opener=None) -> dict:
        if payload.get("model") != MODEL:
            raise ReviewError("unexpected Go Decision model")
        request_bytes = canonical(payload)
        if len(request_bytes) > 4_100_000:
            raise ReviewError("Go Decision request exceeded the bounded pilot input size")
        identity, key = request_identity(evidence, request_bytes)
        if not quota_only:
            raise ReviewError("Go pilot must be explicitly authorized for included quota")
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if connection.execute("SELECT 1 FROM response WHERE request_sha256=?", (key,)).fetchone():
                return self.replay(self.path, evidence, payload)
            if connection.execute("SELECT 1 FROM response WHERE source_sha256=? AND physical_page=?",
                                  (identity["source_sha256"], identity["physical_page"])).fetchone():
                raise ReviewError("the previously attempted source page has a different request hash")
            token = credential()
            if not token:
                raise ReviewError("OpenCode Go-specific credential unavailable")
            current = connection.execute("SELECT DISTINCT source_sha256 FROM response").fetchall()
            if identity["source_sha256"] not in {row[0] for row in current} and len(current) >= MAX_SOURCES:
                raise ReviewError("30 original filings have already entered this Go pilot")
            reserved = connection.execute("SELECT reserved,charged_quota FROM response").fetchall()
            if sum((Decimal(done if done is not None else amount) for amount, done in reserved), Decimal(0)) + RESERVE > MAX_ALLOWANCE:
                raise ReviewError("the pilot's reserved Go allowance is exhausted")
            quota(token, opener=opener)
            connection.execute("INSERT INTO response VALUES (?, ?, ?, ?, NULL, NULL, NULL)",
                               (key, identity["source_sha256"], identity["physical_page"], str(RESERVE)))
        # An ambiguous network failure leaves the reservation. No retry can
        # duplicate the request or release that held allowance.
        raw = get_json(DECISIONS, token, body=request_bytes, opener=opener)
        raw_checksum = digest(raw)
        with self._connect() as connection:
            connection.execute("UPDATE response SET reply=?,response_sha256=? WHERE request_sha256=?",
                               (raw, raw_checksum, key))
        try:
            response = json.loads(raw)
            accounted = billing(response)
        except (TypeError, ValueError, AttributeError) as exc:
            if isinstance(exc, ReviewError):
                raise
            raise ReviewError("Go Decision response was unreadable") from None
        with self._connect() as connection:
            connection.execute("UPDATE response SET charged_quota=? WHERE request_sha256=?", (str(accounted), key))
        return {"identity": identity, "provider": PROVIDER, "request_sha256": key,
                "response_sha256": digest(canonical(response)), "provider_reply_sha256": raw_checksum,
                "response": response}
