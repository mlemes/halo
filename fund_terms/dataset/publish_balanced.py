#!/usr/bin/env python3
"""Publish one completed balanced Fund Terms inventory (metadata only): --release DIR --edition SLUG."""
import argparse, csv, hashlib, io, json, re, zipfile, unicodedata
from collections import Counter
from urllib.parse import urlsplit, unquote
from pathlib import Path

REPO = "gambitech/whitecircle-halo-finance-2026"
CATEGORIES = {
    "BR": ("Renda Fixa", "Ações", "Multimercado", "Cambial", "FII", "FIDC", "FIP"),
    "US": ("Credit", "Real Estate", "PE/Venture Capital", "Multistrategy", "Equity", "Derivatives/ Insurance linked securities", "Other", "Fund of Hedge Funds"),
}
EXPECTED = {country: len(names) for country, names in CATEGORIES.items()}
EXPANDED_CATEGORIES = {"BR": CATEGORIES["BR"] + ("ETF",), "US": CATEGORIES["US"][:-1] + ("Alternative Funds of Funds",)}
LEGACY_EDITION = "balanced-documents-2026-12-03-legacy-v1"
EXPANDED_EDITION = "balanced-documents-2026-12-03-expanded-v1"
EXTENSIONS = {"pdf", "docx", "htm", "html", "txt"}
TOP_FIELDS = {"schema", "schema_version", "target", "categories", "quotas", "counts", "availability", "totals", "countries", "BR", "US", "sources", "documents", "mode", "exact_totals", "category_quotas", "taxonomy", "taxonomy_edition", "expanded_categories", "us_strategy_map"}
DOC_FIELDS = {"country", "category", "fund_id", "filing_id", "document_id", "sha256", "format", "bytes", "filed_on", "official_url", "source_url", "retrieved_from", "index_url", "capture_url", "source_archive", "source", "source_manifest", "source_manifest_sha256", "local_path", "source_path", "archive_local_path", "output_path", "class_id", "manager", "structure", "annex", "document_type", "role", "document_date", "form", "primary_document", "fund_name", "reuse_terms", "provenance", "register_category"}
CSV_FIELDS = {"country", "category", "fund_id", "filing_id", "document_id", "sha256", "format", "filed_on", "official_url", "retrieved_from", "source", "local_path", "output_path"}
SECRET = re.compile(r"(?i)(hf_[a-z0-9]{20,}|bearer\s+\S{16,}|api[_-]?key\s*[:=]|password\s*[:=]|secret\s*[:=]|token\s*[:=]|-----BEGIN )")
HEX = re.compile(r"^[0-9a-f]{64}$")
digest = lambda raw: hashlib.sha256(raw).hexdigest()
def strings(value):
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        return (s for item in value for s in strings(item))
    return (value,) if isinstance(value, str) else ()
def validate(release):
    manifest_path, csv_path = release / "manifest.json", release / "documents.csv"
    raw, raw_csv = manifest_path.read_bytes(), csv_path.read_bytes()
    manifest, reader = json.loads(raw), csv.DictReader(io.StringIO(raw_csv.decode("utf-8")))
    rows = list(reader)
    if len(reader.fieldnames or ()) != len(CSV_FIELDS) or set(reader.fieldnames or ()) != CSV_FIELDS:
        raise ValueError("documents.csv columns are not the approved metadata schema")
    if not set(manifest) <= TOP_FIELDS or manifest.get("schema") != "balanced-document-release":
        raise ValueError("manifest fields or schema are not approved")
    documents = manifest.get("documents")
    if not isinstance(documents, list): raise ValueError("manifest lacks documents")
    for document in documents:
        if not isinstance(document, dict) or not set(document) <= DOC_FIELDS:
            raise ValueError("manifest document fields are not approved")
        fmt, out = str(document.get("format") or "").lower(), str(document.get("output_path") or "")
        if fmt not in EXTENSIONS or Path(out).suffix.lower().lstrip(".") not in EXTENSIONS:
            raise ValueError("raw or unexpected document extension")
        if not HEX.fullmatch(str(document.get("sha256") or "")): raise ValueError("invalid document sha256")
    for value in strings([manifest, rows]):
        if len(value) > 2048 or any(ord(ch) < 32 for ch in value) or SECRET.search(value):
            raise ValueError("manifest contains raw text, a credential, or unsafe metadata")
        if value.startswith("/") or re.match(r"^[A-Za-z]:[\\/]", value) or "\\\\" in value:
            raise ValueError("manifest contains an absolute workstation path")
    totals = manifest.get("totals")
    if not isinstance(totals, dict) or not totals or not set(totals) <= set(EXPECTED):
        raise ValueError("invalid countries")
    actual = dict(Counter(row.get("country") for row in rows))
    if actual != totals: raise ValueError("inventory totals disagree")
    exact = manifest.get("mode") == "exact"
    expanded = manifest.get("expanded_categories", False)
    if type(expanded) is not bool:
        raise ValueError("invalid taxonomy edition")
    edition = EXPANDED_EDITION if expanded else LEGACY_EDITION
    if "taxonomy_edition" in manifest and manifest["taxonomy_edition"] != edition:
        raise ValueError("invalid taxonomy edition")
    if expanded and (not exact or manifest.get("taxonomy_edition") != edition):
        raise ValueError("expanded taxonomy requires an exact release")
    if "taxonomy" in manifest and manifest["taxonomy"] != {"edition": edition, "expanded": expanded, "categories": manifest.get("categories")}:
        raise ValueError("taxonomy metadata disagrees")
    if "us_strategy_map" in manifest:
        provenance = manifest["us_strategy_map"]
        if not isinstance(provenance, dict) or set(provenance) != {"schema", "version", "path", "sha256", "rule_count", "rules"} or not isinstance(provenance["rules"], list) or provenance["rule_count"] != len(provenance["rules"]):
            raise ValueError("invalid strategy map metadata")
        for rule in provenance["rules"]:
            if not isinstance(rule, dict) or set(rule) != {"cik", "category", "from", "through", "proof_url"} or not isinstance(rule["proof_url"], str):
                raise ValueError("invalid strategy map rule metadata")
            proof = urlsplit(rule["proof_url"])
            if proof.scheme != "https" or not proof.hostname or proof.username or proof.password or re.search(r"(?i)[\w.+-]+@[\w.-]+", unquote(rule["proof_url"])):
                raise ValueError("unsafe strategy map proof URL")
    selected_categories = EXPANDED_CATEGORIES if expanded else CATEGORIES
    if manifest.get("mode") not in (None, "exact"):
        raise ValueError("unknown release mode")
    if not exact and set(totals) != set(EXPECTED):
        raise ValueError("legacy release must contain both countries")
    if exact and (manifest.get("exact_totals") != totals or manifest.get("quotas") != totals):
        raise ValueError("exact country totals disagree")
    for country in totals:
        categories = manifest.get("counts", {}).get(country, {})
        names = manifest.get("categories", {}).get(country, [])
        if not isinstance(categories, dict) or not isinstance(names, list) or len(names) != len(selected_categories[country]) or len(set(names)) != len(names) or set(names) != set(categories) or set(names) != set(selected_categories[country]):
            raise ValueError("invalid categories")
        info = manifest.get("countries", {}).get(country)
        if not isinstance(info, dict) or manifest.get(country) != info or info.get("counts") != categories or info.get("total") != totals[country]:
            raise ValueError("country metadata disagrees")
        counts = dict(Counter(row["category"] for row in rows if row["country"] == country))
        if counts != categories or any(type(n) is not int or n <= 0 for n in categories.values()):
            raise ValueError("CSV category counts disagree")
        if exact:
            if manifest.get("category_quotas", {}).get(country) != categories or info.get("category_quotas") != categories or info.get("exact_total") != totals[country] or max(categories.values()) - min(categories.values()) > 1:
                raise ValueError("exact quotas are not evenly balanced")
        else:
            quota = manifest.get("quotas", {}).get(country)
            if type(quota) is not int or quota <= 0 or any(n != quota for n in categories.values()) or actual[country] != quota * EXPECTED[country]:
                raise ValueError("inventory is not balanced")
    if len(rows) != len(documents): raise ValueError("document count mismatch")
    seen_hashes, seen_ids, seen_paths = set(), set(), set()
    for row, document in zip(rows, documents):
        if None in row or any(row[k] != str(document.get(k) if document.get(k) is not None else "") for k in CSV_FIELDS):
            raise ValueError("CSV and manifest metadata disagree")
        country, sha, fmt = row["country"], row["sha256"], row["format"]
        identity = unquote(urlsplit(row["document_id"]).path).rstrip("/").rsplit("/", 1)[-1]
        path = row["output_path"]
        parts = path.split("/")
        category_path = unicodedata.normalize("NFKD", row["category"]).encode("ascii", "ignore").decode("ascii")
        category_path = re.sub(r"[^A-Za-z0-9._-]+", "_", category_path).strip("._-") or "_"
        if (not identity or not row["fund_id"] or not row["filing_id"] or
            len(parts) != 3 or parts[0] != country or parts[1] != category_path or
            parts[2] != sha + "." + fmt or fmt not in EXTENSIONS):
            raise ValueError("invalid identity or output path")
        key = (country, identity)
        if sha in seen_hashes or key in seen_ids or path in seen_paths:
            raise ValueError("duplicate original, identity, or output path")
        seen_hashes.add(sha); seen_ids.add(key); seen_paths.add(path)
        file = release / path
        if file.is_symlink() or not file.resolve().is_relative_to(release.resolve()):
            raise ValueError("unsafe output path")
        data = file.read_bytes()
        if type(document.get("bytes")) is not int or len(data) != document["bytes"] or digest(data) != sha:
            raise ValueError("original size or digest mismatch: " + path)
        if fmt == "pdf" and not data.startswith(b"%PDF-"):
            raise ValueError("invalid PDF magic: " + path)
        if fmt == "docx":
            try:
                with zipfile.ZipFile(io.BytesIO(data)) as archive:
                    if not {"[Content_Types].xml", "word/document.xml"} <= set(archive.namelist()): raise ValueError("invalid DOCX")
            except zipfile.BadZipFile as exc:
                raise ValueError("invalid DOCX: " + path) from exc
        if fmt in {"htm", "html", "txt"} and (not data or b"\x00" in data[:1024]):
            raise ValueError("invalid text document: " + path)
    return raw, raw_csv, actual
def remote(repo, revision, name):
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo_id=repo, repo_type="dataset", filename=name, revision=revision,
                                token=True, force_download=True)).read_bytes()
def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", required=True)
    parser.add_argument("--edition")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--expect-br", type=int)
    parser.add_argument("--expect-us", type=int)
    args = parser.parse_args(argv)
    if not args.verify_only and (not args.edition or args.edition in {".", ".."} or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", args.edition)): raise ValueError("edition must be one safe path component")
    raw_manifest, raw_csv, counts = validate(Path(args.release))
    expected = {country: value for country, value in (("BR", args.expect_br), ("US", args.expect_us)) if value is not None}
    if expected and (any(value <= 0 for value in expected.values()) or counts != expected):
        raise ValueError("release does not match expected country totals")
    if args.verify_only:
        print(json.dumps({"counts": counts, "category_counts": json.loads(raw_manifest)["counts"]}, ensure_ascii=False, sort_keys=True))
        return
    from huggingface_hub import CommitOperationAdd, HfApi, get_token
    files = {"manifest.json": raw_manifest, "documents.csv": raw_csv}
    if not get_token(): raise RuntimeError("private dataset credential missing")
    api = HfApi()
    info = api.dataset_info(REPO, token=True)
    if info.private is not True: raise RuntimeError("intended dataset is not private")
    head, paths = info.sha, {s.rfilename for s in info.siblings}
    prefix = "fund-terms-review/sources/%s/" % args.edition
    changes = {}
    for name, raw in files.items():
        destination = prefix + name
        if destination in paths and remote(REPO, head, destination) != raw:
            raise ValueError("refusing to overwrite different content at " + destination)
        if destination not in paths:
            changes[destination] = raw
    operations = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=data) for name, data in changes.items()]
    revision = head
    if operations:
        revision = api.create_commit(repo_id=REPO, repo_type="dataset", operations=operations,
                                     parent_commit=head, token=True,
                                     commit_message="Add %s balanced source inventory" % args.edition).oid
    if api.dataset_info(REPO, revision=revision, token=True).private is not True:
        raise RuntimeError("published revision is not private")
    for name, raw in files.items():
        destination = prefix + name
        if digest(remote(REPO, revision, destination)) != digest(raw):
            raise ValueError("immutable readback mismatch at " + destination)
    base = "https://huggingface.co/datasets/%s/blob/%s/" % (REPO, revision)
    print(json.dumps({"commit": revision, "counts": counts,
                      "urls": {name: base + prefix + name for name in files}}, sort_keys=True))


if __name__ == "__main__":
    main()
