#!/usr/bin/env python3
"""Collect original CVM and EDGAR filings and dated rule evidence into a local cache."""

import argparse
import json
import os
import sys
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import date
from pathlib import Path

# Also allow programmatic invocation of this standalone script with runpy.
if __name__ == "__main__" and str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import filing_rules
from filing_sources import archive_link, check_cvm, discover_cvm, discover_sec, exhibits, fund_id
from filing_store import HASH, Downloader, FilingStore, RegulatorRedirect, checked_url, digest

DOWNLOAD_FIELDS = {"status", "sha256", "bytes", "local_path", "retrieved_on", "retrieved_from"}


def replay_source(entry):
    origin = checked_url(entry["official_url"])
    if origin.hostname == "edgar-mirror.sec-api.io":
        raise ValueError("official_url must identify the regulator")
    url = entry.get("retrieved_from") or entry["official_url"]
    actual = checked_url(url)
    if url != entry["official_url"] and not (
        origin.hostname == "www.sec.gov" and actual.hostname == "edgar-mirror.sec-api.io"
        and origin.path.startswith("/Archives/edgar/data/") and actual.path == origin.path
        and actual.query == origin.query
    ):
        raise ValueError("pinned retrieval URL does not match the official archive path")
    pin = entry.get("sha256")
    if not isinstance(pin, str) or not HASH.fullmatch(pin):
        raise ValueError("pinned source lacks a valid SHA-256")
    return url, pin


def acquire(store, group, entry, replay, validate=None):
    meta = {k: v for k, v in entry.items() if k not in DOWNLOAD_FIELDS}
    url, pin = None, None
    if replay:
        try:
            url, pin = replay_source(entry)
        except (ValueError, KeyError) as exc:
            meta["discovery_issue"] = str(exc)
    return store.acquire(group, meta, url=url, pin=pin, validate=validate)


def read_json(path):
    raw = path.read_bytes()
    return json.loads(raw), digest(raw)


def replay_docs(pilot, cnpjs, ciks, start, end):
    for entry in pilot["documents"]:
        market = entry["jurisdiction"]
        if market not in {"US", "BR"}:
            raise ValueError(f"unrecognized pilot jurisdiction {market!r}")
        ids = ciks if market == "US" else cnpjs
        if ids and fund_id(entry["fund_id"], market) in ids and start <= date.fromisoformat(entry["filed_on"]) <= end:
            doc = dict(entry)
            source = checked_url(doc["official_url"])
            if market == "US":
                accession = doc["filing_id"]
                directory = f"https://www.sec.gov/Archives/edgar/data/{int(doc['fund_id'])}/{accession.replace('-', '')}/"
                expected = directory + accession + "-index.htm"
                archive_link(expected, doc["official_url"])
                if doc.get("role") != "exhibit" and (doc.get("filing_index") or {}).get("official_url") != expected:
                    doc["discovery_issue"] = "pilot lacks the matching EDGAR accession index"
                    doc.pop("filing_index", None)
            elif source.hostname not in {"web.cvm.gov.br", "cvmweb.cvm.gov.br"}:
                doc["discovery_issue"] = "pilot source is outside the CVM filing service"
            if doc.get("effective_date_evidence_url"):
                doc["effective_date_evidence_role"] = "provenance_only"
            yield doc


def replay_cvm_indexes(store, documents):
    indexes = {(d.get("index_url"), d.get("index_sha256")) for d in documents if d["jurisdiction"] == "BR"}
    for url, checksum in sorted(indexes, key=str):
        acquire(store, "indexes", {"kind": "cvm_annual", "official_url": url, "sha256": checksum}, True, check_cvm)


def collect_document(store, doc, replay_urls):
    replay = replay_urls is not None
    index = doc.pop("filing_index", None)
    if not index:
        acquire(store, "documents", doc, replay)
        return
    listing = {}

    def read_listing(data):
        listing["selected"], listing["other"] = exhibits({**doc, "filing_index": index}, data)

    index_row, _ = acquire(store, "indexes", {**index, "kind": "edgar_filing",
                                               "filing_id": doc["filing_id"]}, replay, read_listing)
    doc["filing_index"] = {k: v for k, v in index_row.items() if k != "kind"}
    if listing:
        doc["other_indexed_files"] = listing["other"]
    acquire(store, "documents", doc, replay)
    for exhibit in listing.get("selected", []):
        exhibit["index_sha256"] = index_row["sha256"]
        if replay:
            if exhibit["official_url"] not in replay_urls or not exhibit["official_url"]:
                exhibit["discovery_issue"] = exhibit.get("discovery_issue") or "selected exhibit has no pilot hash pin"
                acquire(store, "documents", exhibit, False)
            continue
        acquire(store, "documents", exhibit, False)


def supplemental_rules(path):
    if not path:
        return [], None
    rules, checksum = read_json(path)
    if not isinstance(rules, list):
        raise ValueError("additional legal evidence must be a JSON array")
    for rule in rules:
        market = rule["jurisdiction"]
        if market not in {"BR", "US"}:
            raise ValueError("unsupported rule jurisdiction")
        rule["fund_id"] = fund_id(rule["fund_id"], market)
        for k in ("rule_id", "locator", "official_url", "published_on", "effective_on", "expected_sha256"):
            if not isinstance(rule.get(k), str) or not rule[k]:
                raise ValueError(f"additional rule needs {k}")
        url = checked_url(rule["official_url"])
        allowed = {"www.sec.gov", "www.ecfr.gov"} if market == "US" else {"conteudo.cvm.gov.br"}
        if url.hostname not in allowed or not HASH.fullmatch(rule["expected_sha256"]):
            raise ValueError("additional rule requires a regulator URL and SHA-256")
        for k in ("published_on", "effective_on", "effective_until"):
            if rule.get(k):
                rule[k] = date.fromisoformat(rule[k]).isoformat()
        if rule.get("effective_until") and rule["effective_until"] <= rule["effective_on"]:
            raise ValueError("rule effective_until must be later than effective_on")
    return rules, checksum


def check_us_rule(data):
    section = ET.fromstring(data)
    if not any(node.get("N") == "270.23c-3" for node in section.iter()):
        raise ValueError("dated eCFR response does not contain section 270.23c-3")


def collect_rules(store, documents, supplements):
    by_date = defaultdict(list)
    for doc in documents:
        by_date[doc["jurisdiction"], doc["filed_on"]].append(doc)
    for (market, day), filings in sorted(by_date.items()):
        for_market = filing_rules.rules_for(market, day)
        for rule in for_market:
            ids = sorted({(doc["fund_id"], doc["filing_id"]) for doc in filings if doc["filing_id"]})
            meta = {**rule, "filings": [{"fund_id": fund, "filing_id": filing} for fund, filing in ids]}
            validate = check_us_rule if rule["rule_id"] == "17-cfr-270.23c-3-b5" else None
            store.acquire("rules", meta, pin=rule.get("expected_sha256"), validate=validate)
        for doc in filings:
            found = False
            for rule in supplements:
                if (market == rule["jurisdiction"] and fund_id(doc["fund_id"], market) == rule["fund_id"]
                        and max(rule["effective_on"], rule["published_on"]) <= day
                        and (not rule.get("effective_until") or day < rule["effective_until"])):
                    meta = {**rule, "as_of": day, "filing_id": doc["filing_id"]}
                    store.acquire("rules", meta, pin=rule["expected_sha256"])
                    found = True
            if not for_market and not found:
                store.errors(doc["official_url"], f"no dated legal source configured for {market} on {day}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, type=date.fromisoformat, help="first receipt/filing date (inclusive)")
    parser.add_argument("--end", required=True, type=date.fromisoformat, help="last receipt/filing date (inclusive)")
    parser.add_argument("--cnpj", action="append", default=[], help="Brazilian fund/class CNPJ (repeatable)")
    parser.add_argument("--cik", action="append", default=[], help="U.S. registrant CIK (repeatable)")
    parser.add_argument("--user-agent", default=os.environ.get("SEC_USER_AGENT"), help="organization and SEC contact email")
    parser.add_argument("--output", type=Path, default=Path(".cache/fund-terms-step1"))
    parser.add_argument("--refresh", action="store_true", help="refetch source URLs and keep prior versions")
    parser.add_argument("--pilot-manifest", type=Path, help="replay the SHA-pinned pilot instead of discovering filings")
    parser.add_argument("--rules-file", type=Path, help="dated supplemental authorities for a specific fund")
    args = parser.parse_args()
    urllib.request.install_opener(urllib.request.build_opener(RegulatorRedirect()))
    if args.start > args.end or not (args.cnpj or args.cik):
        parser.error("specify an inclusive date range and at least one CNPJ or CIK")
    try:
        cnpjs = sorted({fund_id(value, "BR") for value in args.cnpj})
        ciks = sorted({fund_id(value, "US") for value in args.cik})
        supplement, rules_hash = supplemental_rules(args.rules_file)
        pilot, pilot_hash = read_json(args.pilot_manifest) if args.pilot_manifest else (None, None)
        if args.pilot_manifest and (not isinstance(pilot, dict) or not isinstance(pilot.get("documents"), list)):
            raise ValueError("pilot manifest must have a documents array")
        query = {"mode": "pilot_replay" if pilot is not None else "live_discovery", "start": args.start.isoformat(),
                 "end": args.end.isoformat(), "cnpjs": cnpjs, "ciks": ciks, "pilot_sha256": pilot_hash,
                 "supplemental_rules_sha256": rules_hash}
        store = FilingStore(args.output, query, Downloader(args.user_agent), args.refresh)
        with store.locked():
            if pilot is not None:
                docs = list(replay_docs(pilot, cnpjs, ciks, args.start, args.end))
                replay_cvm_indexes(store, docs)
            else:
                docs = discover_cvm(store, cnpjs, args.start, args.end) if cnpjs else []
                for cik in ciks:
                    docs.extend(discover_sec(store, cik, args.start, args.end))
            replay_urls = {doc["official_url"] for doc in docs} if pilot is not None else None
            for doc in docs:
                collect_document(store, dict(doc), replay_urls)
            collect_rules(store, docs, supplement)
            store.verify_files()
            matched = {fund_id(d["fund_id"], d["jurisdiction"]) for d in docs}
            store.manifest["unmatched_funds"] = sorted((set(ciks) | set(cnpjs)) - matched)
            store.manifest["matched_filing_ids"] = sorted({d["filing_id"] for d in docs if d["filing_id"]})
            if not docs and not store.manifest["errors"]:
                store.errors(None, "no matching filings for the selected funds and dates")
            status = "incomplete" if store.manifest["errors"] else "complete"
            store.manifest["status"] = status
            store.save()
        print(f"{status} ({query['mode']}): {len(docs)} matching filings; "
              f"{len(store.manifest['rules'])} rule records. {store.path}")
        for error in store.manifest["errors"]:
            print(f"{error['source']}: {error['reason']}", file=sys.stderr)
        return int(status != "complete")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
