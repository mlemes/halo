#!/usr/bin/env python3
"""Extend Step 1 dated-rule and exhibit inventories to balanced/us-extra.

Run from the batch project root after a live operator supplies SEC_USER_AGENT.
Outputs are confined to balanced/support; archived inputs are only read.
"""
import argparse, gzip, hashlib, json, os, re, sys, tempfile, time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path
from threading import Lock
from urllib.error import HTTPError, URLError
from urllib.parse import quote, unquote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen

RULE_ID = "17-cfr-270.23c-3-b5"
RULE = {"rule_id": RULE_ID, "locator": "17 CFR 270.23c-3(b)(5), including exceptions (i) and (ii)",
        "scope": "Ordinary interval-fund repurchases. Check for fund-specific exemptive relief."}
SELECT = re.compile(r"repurchas|redemption|redeem|tender|prospectus|statement of additional information", re.I)
SEC_HOSTS = {"www.sec.gov", "data.sec.gov"}
ALLOWED = SEC_HOSTS | {"www.ecfr.gov"}
LOCK, NEXT_SEC = Lock(), [0.0]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            tmp.write(data); tmp.flush(); os.fsync(tmp.fileno())
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def save(path, value):
    atomic_write(path, (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode())


def safe_url(url):
    p = urlsplit(url or "")
    if p.scheme != "https" or p.hostname not in ALLOWED or p.username or p.password or p.port not in (None, 443):
        raise ValueError("source URL is not an allowed official HTTPS endpoint")
    return p


class Redirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = safe_url(newurl)
        origin = safe_url(req.full_url)
        if (origin.hostname in SEC_HOSTS) != (target.hostname in SEC_HOSTS):
            raise ValueError("redirect crosses official service boundary")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


OPENER = build_opener(Redirect)


def fetch(url, accept, limit):
    safe_url(url)
    sec = urlsplit(url).hostname in SEC_HOSTS
    headers = {"Accept": accept, "Accept-Encoding": "gzip"}
    if sec:
        headers["User-Agent"] = os.environ.get("SEC_USER_AGENT", "")
        if not re.search(r"[^\s@]+@[^\s@]+\.[^\s@]+", headers["User-Agent"]) or len(headers["User-Agent"]) < 10:
            raise ValueError("SEC_USER_AGENT must name an organization and contact email")
    else:
        headers["User-Agent"] = "FundTermsReview/1.0"
    for attempt in range(3):
        if sec:
            with LOCK:
                time.sleep(max(0, NEXT_SEC[0] - time.monotonic()))
                NEXT_SEC[0] = time.monotonic() + 0.2
        try:
            with OPENER.open(Request(url, headers=headers), timeout=30) as rsp:
                final = rsp.geturl(); safe_url(final)
                body = rsp.read(limit + 1)
                if rsp.headers.get("Content-Encoding", "").lower() == "gzip":
                    body = gzip.decompress(body)
                secret = os.environ.get("SEC_USER_AGENT", "")
                if secret and secret.encode() in body:
                    raise ValueError("response contains the configured contact")
                if len(body) > limit:
                    raise ValueError("response exceeds size limit")
                if sec and urlsplit(final).hostname not in SEC_HOSTS:
                    raise ValueError("SEC request redirected off the official SEC host")
                return body, final
        except HTTPError as exc:
            code = exc.code; retry = exc.headers.get("Retry-After", "")
            exc.close()
            if code not in (429, 502, 503, 504) or attempt == 2:
                raise ValueError(f"official endpoint returned HTTP {code}") from None
            try:
                delay = max(4.0, float(retry))
            except ValueError:
                try:
                    delay = max(4.0, parsedate_to_datetime(retry).timestamp() - time.time())
                except (ValueError, TypeError):
                    delay = 30.0
            if code == 429:
                delay = max(delay, 60.0)
            with LOCK:
                NEXT_SEC[0] = max(NEXT_SEC[0], time.monotonic() + delay)
        except (URLError, OSError) as exc:
            if attempt == 2:
                raise ValueError("official endpoint unavailable") from None
            time.sleep(2 ** attempt)
    raise ValueError("official endpoint unavailable")


def valid_rule(data):
    if not data or len(data) > 300000:
        raise ValueError("dated rule response is empty or too large")
    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        raise ValueError("dated rule response is not XML") from None
    sections = [node for node in root.iter() if node.get("N") == "270.23c-3"]
    if not sections:
        raise ValueError("dated rule response lacks section 270.23c-3")
    text = " ".join(" ".join(node.itertext()) for node in sections)
    if len(text.strip()) < 200 or not all(marker in text for marker in ("(b)", "(5)", "(i)", "(ii)")):
        raise ValueError("dated rule response lacks usable rule text")


def rule_url(day):
    return (f"https://www.ecfr.gov/api/versioner/v1/full/{day}/title-17.xml"
            "?part=270&section=270.23c-3")


def verified_file(root, row):
    if not row.get("sha256") or not row.get("local_path"):
        return False
    p = root / row["local_path"]
    if not p.is_file() or p.stat().st_size != row.get("bytes", -1):
        return False
    data = p.read_bytes()
    return digest(data) == row["sha256"]


def rule_record(root, out, day, offline):
    candidates = (out / "rules/dates" / f"{day}.json", root / "us/rules/dates" / f"{day}.json")
    for path in candidates:
        if not path.is_file():
            continue
        try:
            old = json.loads(path.read_bytes())
            if old.get("as_of") != day or old.get("rule_id") != RULE_ID or old.get("sha256") != digest(
                    (root / "us/rules" / old["local_path"]).read_bytes() if path == candidates[1]
                    else (root / old["local_path"]).read_bytes()):
                continue
            base = root / "us/rules" if path == candidates[1] else root
            data = (base / old["local_path"]).read_bytes()
            valid_rule(data)
            return {**RULE, "as_of": day, "official_url": old.get("official_url", rule_url(day)),
                    "status": "reused-verified", "sha256": old["sha256"], "bytes": len(data),
                    "local_path": ("us/rules/" + old["local_path"]) if path == candidates[1] else old["local_path"],
                    "retrieved_from": old.get("retrieved_from", old.get("official_url", rule_url(day)))}, None
        except (OSError, ValueError, KeyError, TypeError):
            continue
    if offline:
        return None, "no verified cached historical rule for this filing date (offline)"
    try:
        data, final = fetch(rule_url(day), "application/xml", 300001)
        valid_rule(data)
        h = digest(data)
        blob = out / "objects" / h
        if not blob.is_file() or digest(blob.read_bytes()) != h:
            atomic_write(blob, data)
        row = {**RULE, "as_of": day, "official_url": rule_url(day), "status": "downloaded-verified",
               "sha256": h, "bytes": len(data), "local_path": str(blob.relative_to(root)),
               "retrieved_from": final, "retrieved_on": datetime.now(timezone.utc).date().isoformat()}
        atomic_write(out / "rules/dates" / f"{day}.json", (json.dumps(row, indent=2) + "\n").encode())
        return row, None
    except (OSError, ValueError) as exc:
        return None, str(exc)


class IndexHTML(HTMLParser):
    def __init__(self):
        super().__init__(); self.rows = []; self.row = None; self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        elif tag in ("td", "th") and self.row is not None:
            self.cell = {"text": "", "href": None}; self.row.append(self.cell)
        elif tag == "a" and self.cell is not None:
            self.cell["href"] = dict(attrs).get("href")

    def handle_data(self, data):
        if self.cell is not None:
            self.cell["text"] += data

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            self.cell["text"] = " ".join(self.cell["text"].split()); self.cell = None
        elif tag == "tr" and self.row is not None:
            self.rows.append(self.row); self.row = None


def index_items(body, index_url, folder, primary, aid):
    text = body.decode("utf-8", "replace")
    parser = IndexHTML(); parser.feed(text)
    items = {}
    for row in parser.rows:
        for cell in row:
            href = cell.get("href")
            if not href:
                continue
            url = folder + unquote(urlsplit(href).path.rsplit("/", 1)[-1])
            name = unquote(urlsplit(url).path.rsplit("/", 1)[-1])
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or not url.startswith(folder):
                continue
            words = [c["text"] for c in row if c["text"]]
            desc = max((w for w in words if w != name), key=len, default="")
            items.setdefault(name, {"name": name, "type": Path(name).suffix.lower().lstrip("."),
                                    "description": desc, "official_url": url})
    if not items and text.lstrip().startswith("{"):
        data = json.loads(text)
        directory = data.get("directory", {})
        if directory.get("name", "").rstrip("/") != urlsplit(folder).path.rstrip("/"):
            raise ValueError("official index directory does not match accession")
        for item in directory.get("item", []):
            name = item.get("name", "")
            if re.fullmatch(r"[A-Za-z0-9_.-]+", name):
                items[name] = {"name": name, "type": Path(name).suffix.lower().lstrip("."),
                               "description": None,
                               "official_url": folder + quote(name), "bytes": item.get("size")}
    if primary.lower() not in {n.lower() for n in items}:
        raise ValueError("official index does not list the manifest primary document")
    if (aid + ".txt").lower() not in {n.lower() for n in items}:
        raise ValueError("official index lacks the complete submission")
    return [v for k, v in items.items() if k.lower() != primary.lower()]


def inventory_receipt(items, source, filename_only):
    for item in items:
        item.update(selected=None if filename_only else bool(SELECT.search(
            " ".join(str(item.get(k, "")) for k in ("name", "type", "description")))),
            status="inventory only")
    return {"status": "verified", "category": "official filing index inventory",
            "coverage": "filenames-only" if filename_only else "descriptive",
            "source": source, "primary_listed": True, "documents_besides_primary": items,
            "selected_count": None if filename_only else sum(item["selected"] for item in items)}


def inventory(root, out, doc, prior, offline):
    if prior and prior.get("status") == "verified" and prior.get("source") and verified_file(root, prior["source"]):
        try:
            cik, aid = str(int(doc["cik"])), doc["accessionNumber"]
            folder = "https://www.sec.gov/Archives/edgar/data/{}/{}/".format(cik, aid.replace("-", ""))
            source = prior["source"]
            items = index_items((root / source["local_path"]).read_bytes(), source["official_url"], folder, doc["primaryDocument"], aid)
            if {item["name"].lower() for item in items} == {item["name"].lower() for item in prior.get("documents_besides_primary", [])} and prior.get("primary_listed"):
                return inventory_receipt(items, source, (root / source["local_path"]).read_bytes().lstrip().startswith(b"{")), None
        except (OSError, ValueError, KeyError, TypeError):
            pass
    cik, aid = str(int(doc["cik"])), doc["accessionNumber"]
    folder = f"https://www.sec.gov/Archives/edgar/data/{cik}/{aid.replace('-', '')}/"
    urls = ((folder + f"{aid}-index.htm", "official SEC filing index HTML", "text/html"),
            (folder + "index.json", "official SEC EDGAR index JSON", "application/json"))
    errors = []
    if offline:
        return None, "no verified cached official filing index (offline)"
    for url, kind, accept in urls:
        try:
            body, final = fetch(url, accept, 4000000)
            items = index_items(body, url, folder, doc["primaryDocument"], aid)
            h = digest(body); blob = out / "objects" / h
            if not blob.is_file() or digest(blob.read_bytes()) != h:
                atomic_write(blob, body)
            source = {"type": kind, "official_url": url, "retrieved_from": final, "sha256": h,
                      "bytes": len(body), "local_path": str(blob.relative_to(root))}
            return inventory_receipt(items, source, body.lstrip().startswith(b"{")), None
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(str(exc))
    return None, "; ".join(errors) or "official filing index unavailable"


def prior_record(out, aid):
    p = out / "records" / f"{aid}.json"
    try:
        return json.loads(p.read_bytes()) if p.is_file() else None
    except (OSError, ValueError):
        return None


def same_input(rec, doc):
    return rec and rec.get("accession") == doc.get("accessionNumber") and all(
        rec.get(k) == doc.get(k) for k in ("cik", "filingDate", "form", "primaryDocument")) and (
        rec.get("primary", {}).get("official_url") == doc.get("official_url"))


def primary_status(root, doc):
    p = root / str(doc.get("local_path", ""))
    if p.is_file() and p.stat().st_size == doc.get("bytes") and digest(p.read_bytes()) == doc.get("sha256"):
        return {"status": "archived-verified", "local_path": doc["local_path"], "sha256": doc["sha256"],
                "bytes": doc["bytes"], "official_url": doc["official_url"]}
    return {"status": "manifest-only", "official_url": doc["official_url"],
            "reason": "archived primary is absent or does not match the manifest"}


def run(root, batch, out, offline, refresh):
    source_path = batch / "manifest.json"
    raw = source_path.read_bytes(); manifest = json.loads(raw)
    docs = manifest.get("documents")
    if not isinstance(docs, list):
        raise ValueError("batch manifest has no documents array")
    aids = [d.get("accessionNumber") for d in docs]
    if len(aids) != len(set(aids)) or len(aids) != 41:
        raise ValueError("batch manifest must supply 41 unique accession records")
    for doc in docs:
        for key in ("accessionNumber", "cik", "filingDate", "form", "primaryDocument", "official_url"):
            if not doc.get(key):
                raise ValueError(f"manifest record lacks {key}")
        if not re.fullmatch(r"\d{10}-\d{2}-\d{6}", doc["accessionNumber"]) or not re.fullmatch(r"\d{1,10}", str(doc["cik"])):
            raise ValueError("invalid accession or CIK")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", doc["primaryDocument"]):
            raise ValueError("invalid primary document filename")
        datetime.strptime(doc["filingDate"], "%Y-%m-%d")
        safe_url(doc["official_url"])
        if urlsplit(doc["official_url"]).hostname not in SEC_HOSTS or "/Archives/edgar/data/" not in doc["official_url"]:
            raise ValueError("manifest primary is not an official SEC Archives URL")
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", doc["filingDate"]):
            raise ValueError("manifest filing date is not ISO")
    out.mkdir(parents=True, exist_ok=True)
    gi = out / ".gitignore"
    if not gi.is_file():
        atomic_write(gi, b"*\n")
    previous = json.loads((out / "manifest.json").read_bytes()) if (out / "manifest.json").is_file() else {}
    old = {r.get("accession"): r for r in previous.get("documents", []) if isinstance(r, dict)}
    records, retried = [], 0
    for doc in docs:
        aid = doc["accessionNumber"]; before = prior_record(out, aid)
        if not same_input(before, doc):
            before = None
        was_incomplete = not before or before.get("status") != "complete"
        retried += int(bool(before) and was_incomplete)
        attempts = (before or {}).get("attempts", 0) + int(was_incomplete or refresh)
        rule, rule_error = (None, None)
        reuse_rules = [] if refresh else (before or {}).get("rules", [])
        for row in reuse_rules:
            if (row.get("status") in ("reused-verified", "downloaded-verified")
                    and row.get("as_of") == doc["filingDate"] and row.get("rule_id") == RULE_ID
                    and verified_file(root, row)):
                try:
                    valid_rule((root / row["local_path"]).read_bytes())
                    rule = row; break
                except (OSError, ValueError):
                    pass
        if rule is None:
            rule, rule_error = rule_record(root, out, doc["filingDate"], offline)
        inventory_row, inv_error = (None, None)
        if not refresh and before and before.get("inventory"):
            inventory_row, inv_error = inventory(root, out, doc, before["inventory"], offline)
        else:
            inventory_row, inv_error = inventory(root, out, doc, None, offline)
        unresolved = []
        if rule is None:
            unresolved.append({"stage": "rules", "category": "historical_rule_unavailable", "reason": rule_error})
        if inventory_row is None:
            unresolved.append({"stage": "inventory", "category": "official_filing_index_unavailable",
                               "reason": inv_error})
        record = {
            "version": 1, "accession": aid, "cik": doc["cik"], "filingDate": doc["filingDate"],
            "form": doc["form"], "primaryDocument": doc["primaryDocument"], "name": doc.get("name"),
            "category": doc.get("category"), "fund_id": doc.get("fund_id"), "attempts": attempts,
            "eligibility": {"status": "eligible", "basis": "listed in balanced/us-extra manifest",
                            "form": doc["form"], "filed_on": doc["filingDate"]},
            "reviewed_applicability": {"status": "not-reviewed", "basis": "source intake only",
                                       "instruction": "Reviewer must confirm fund type, offer conditions and exemptive relief."},
            "primary": primary_status(root, doc),
            "rules": [{**{k: rule.get(k) for k in ("rule_id", "as_of", "locator", "scope", "official_url",
                                                   "status", "sha256", "bytes", "local_path", "retrieved_from")},
                       "applicability": {"status": "not-reviewed", "scope": rule.get("scope")}}] if rule else [],
            "inventory": inventory_row or {"status": "unresolved", "category": "official_filing_index_unavailable",
                                           "reason": inv_error},
            "unresolved": unresolved,
            "status": "complete" if not unresolved else "unresolved",
        }
        save(out / "records" / f"{aid}.json", record)
        records.append(record)
        save(out / "manifest.json", summarize(root, batch, source_path, raw, docs, records, retried))
    result = summarize(root, batch, source_path, raw, docs, records, retried)
    save(out / "manifest.json", result)
    return result


def summarize(root, batch, source_path, raw, docs, records, retried):
    unresolved = {}
    for rec in records:
        for item in rec["unresolved"]:
            unresolved.setdefault(item["category"], []).append(rec["accession"])
    complete = sum(r["status"] == "complete" for r in records)
    return {
        "version": 1, "status": "complete" if len(records) == len(docs) and complete == len(records) else "partial",
        "source_manifest": str(source_path.relative_to(root)), "source_manifest_sha256": digest(raw),
        "generated_on": datetime.now(timezone.utc).date().isoformat(), "retried_accessions": retried,
        "counts": {"input": len(docs), "recorded": len(records), "complete": complete,
                   "unresolved": len(records) - complete,
                   "rule_resolved": sum(bool(r["rules"]) for r in records),
                   "inventory_resolved": sum(r["inventory"].get("status") == "verified" for r in records),
                   "eligibility_eligible": sum(r["eligibility"]["status"] == "eligible" for r in records),
                   "reviewed_applicability_not_reviewed": sum(
                       r["reviewed_applicability"]["status"] == "not-reviewed" for r in records),
                   "inventory_descriptive": sum(r["inventory"].get("coverage") == "descriptive" for r in records),
                   "inventory_filenames_only": sum(r["inventory"].get("coverage") == "filenames-only" for r in records),
                   "exhibit_match_unknown_inventories": sum(r["inventory"].get("coverage") == "filenames-only" for r in records),
                   "selected_exhibits_inventoried": None if any(r["inventory"].get("selected_count") is None for r in records) else sum(r["inventory"]["selected_count"] for r in records),
                   "selected_exhibits_descriptive_inventories": sum(r["inventory"].get("selected_count") or 0 for r in records)},
        "unresolved_by_category": {k: sorted(v) for k, v in sorted(unresolved.items())},
        "retry": {"count": len(records) - complete,
                  "accessions": sorted(r["accession"] for r in records if r["status"] != "complete")},
        "documents": records,
    }


def verify(root, out):
    mpath = out / "manifest.json"
    if not mpath.is_file():
        raise ValueError("support manifest is absent; run before verifying")
    report = json.loads(mpath.read_bytes()); batch = json.loads((root / report["source_manifest"]).read_bytes())
    docs = batch["documents"]; expected = [d["accessionNumber"] for d in docs]
    records = []
    for aid in expected:
        p = out / "records" / f"{aid}.json"
        if not p.is_file():
            raise ValueError(f"missing record {aid}")
        rec = json.loads(p.read_bytes()); records.append(rec)
        if rec.get("accession") != aid or rec.get("eligibility", {}).get("status") != "eligible":
            raise ValueError(f"bad identity or eligibility for {aid}")
        if rec.get("reviewed_applicability", {}).get("status") != "not-reviewed":
            raise ValueError(f"applicability must remain separately unreviewed for {aid}")
        for row in rec.get("rules", []):
            if not verified_file(root, row):
                raise ValueError(f"rule bytes do not verify for {aid}")
        inv = rec.get("inventory", {})
        if inv.get("status") == "verified":
            if not inv.get("primary_listed") or not verified_file(root, inv.get("source", {})):
                raise ValueError(f"inventory source does not verify for {aid}")
        if rec.get("status") == "complete":
            if not rec.get("rules") or inv.get("status") != "verified" or rec.get("unresolved"):
                raise ValueError(f"incomplete completion contract for {aid}")
        elif not rec.get("unresolved"):
            raise ValueError(f"unresolved record lacks a category for {aid}")
        for url in [rec.get("primary", {}).get("official_url")] + [r.get("official_url") for r in rec.get("rules", [])] + [inv.get("source", {}).get("official_url")]:
            if url:
                safe_url(url)
    recomputed = summarize(root, root / "balanced/us-extra", root / report["source_manifest"],
                           (root / report["source_manifest"]).read_bytes(), docs, records, report["retried_accessions"])
    for key in ("counts", "unresolved_by_category", "retry"):
        if report.get(key) != recomputed.get(key):
            raise ValueError(f"aggregate {key} does not match records")
    secret = os.environ.get("SEC_USER_AGENT")
    for path in out.rglob("*.json"):
        text = path.read_text(errors="replace")
        if secret and secret in text:
            raise ValueError("SEC_USER_AGENT was persisted in support output")
        if re.search(r'"(?:user[_-]?agent|authorization|cookie)"\s*:', text, re.I):
            raise ValueError("credential-like key persisted in support output")
    print(json.dumps({"verified": str(out.relative_to(root)), "input": len(expected),
                      "complete": recomputed["counts"]["complete"],
                      "unresolved": recomputed["counts"]["unresolved"],
                      "categories": sorted(recomputed["unresolved_by_category"]),
                      "retry": recomputed["retry"]["count"]}, indent=2))
    return report


def paths(value):
    p = Path(value).resolve()
    if (p / "balanced/us-extra/manifest.json").is_file():
        return p, p / "balanced/us-extra"
    if p.name == "us-extra" and (p / "manifest.json").is_file():
        return p.parent.parent, p
    if p.name == "balanced" and (p / "us-extra/manifest.json").is_file():
        return p.parent, p / "us-extra"
    raise ValueError("--batch must be the project root or the balanced/us-extra batch directory")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True, help="project root or balanced/us-extra directory (absolute or relative)")
    parser.add_argument("--offline", action="store_true", help="use only already verified local artifacts; make no requests")
    parser.add_argument("--refresh", action="store_true", help="retry sources even if a record is complete")
    parser.add_argument("--verify", action="store_true", help="verify support records and referenced bytes after the run")
    args = parser.parse_args()
    try:
        root, batch = paths(args.batch); out = root / "balanced/support"
        report = run(root, batch, out, args.offline, args.refresh)
        print(json.dumps({"status": report["status"], "counts": report["counts"],
                          "retry": report["retry"]["count"], "output": str(out.relative_to(root))}, indent=2))
        if args.verify:
            verify(root, out)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"support_extra: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
