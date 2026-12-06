#!/usr/bin/env python3
"""Package and publish a sealed Fund Terms Markdown edition to the existing private Hub."""
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
from ipaddress import ip_address
from itertools import islice
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from urllib.parse import parse_qsl, unquote, urlsplit

import pyarrow as pa
import pyarrow.parquet as pq

from publish_balanced import EXPANDED_CATEGORIES, HEX, REPO, SECRET, digest

HUB = "https://huggingface.co"
PREFIX = "fund-terms-review/markdown"
REG_PREFIX = "regulatory-alerts/"
REG_REVISION = "b9184e8e1a7af797bc35cd7b24e37c86e7fcbf3e"
REG_FILES = {
    "routing/train.jsonl": (355, "d1c8796126b6571287e12ef79ea34ab0925ff0031289935192d88bfbefd01dbd"),
    "routing/dev.jsonl": (98, "5cff2a0661ef513395482661ab6ef91d002946d2bddbb0298f007757dd7fa73d"),
    "routing/test.jsonl": (48, "088d4c55a90a779903ee8c3e4ce5adbcaba448591be70e5bd42eeee43cab90a1"),
    "amendments/review.jsonl": (9, "58ac809df6a1d74931cab6d7901888521528c0cb3df5d7d65545aa9c9c7dfef8"),
    "amendments/sources.json": (None, "95d98665527b3aabcc43b0d9f2aace8a88aeb9cee72d01023441bc70faccd7af"),
}
REG_NOTICE = "BBRC-NOTICE.txt"
REG_NOTICE_SHA = "ced04aa2565a440a8f4c59163045f19ff3434863bbe4a780a74036332b6bcb85"
REG_LOCAL = Path(__file__).resolve().parents[2] / "ft-hf-regulatory-alerts-br" / "dataset"
LANGUAGES = {"BR": "pt", "US": "en"}
PARTITIONS = {"BR": "accepted-br-pt.parquet", "US": "accepted-us-en.parquet"}
DEFAULT_COUNTS = {
    country: {"categories": dict.fromkeys(EXPANDED_CATEGORIES[country], 125), "ready": ready}
    for country, ready in (("BR", 462), ("US", 1000))
}
META = (
    "source_id", "source_sha256", "country", "language", "category", "document_type",
    "source_format", "source_url", "reuse_terms", "markdown_name", "markdown_sha256",
)
ARROW_SCHEMA = pa.schema([(name, pa.string()) for name in (*META, "markdown")])
PAYLOADS = ("README.md", "inventory.jsonl", *PARTITIONS.values())
FILES = (*PAYLOADS, "manifest.json")
SENSITIVE_TEXT = re.compile(
    r"(?i)\b(?:hf_[a-z0-9]{20,}|sk-(?:proj-)?[a-z0-9_-]{30,}|AKIA[A-Z0-9]{16})\b"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----|\.cache[/\\]fund-terms-step[12][/\\]"
    r"|\bbearer\s+[a-z0-9._~+/-]{24,}"
)


class ReleaseError(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise ReleaseError(message)


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def file_info(path):
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
        return {"sha256": sha, "bytes": size}


def clean_metadata(value):
    require(isinstance(value, str) and 0 < len(value) <= 2048, "invalid metadata string")
    decoded = unquote(value)
    require(not SECRET.search(decoded) and not any(ord(ch) < 32 for ch in decoded)
            and not re.search(r"^(?:/|[A-Za-z]:|file:|\.)|\\|(?:^|/)\.cache(?:/|$)", decoded, re.I),
            "unsafe metadata string")
    return value


def public_url(value):
    url = urlsplit(clean_metadata(value))
    hostname = url.hostname or ""
    try:
        public = ip_address(hostname).is_global
    except ValueError:
        public = bool(re.fullmatch(r"(?:[a-z0-9-]+\.)+[a-z]{2,}", hostname))
        public = public and not hostname.endswith((".local", ".internal", ".localhost", ".lan"))
    require(url.scheme in {"http", "https"} and public
            and not url.username and not url.password and url.port in (None, 80, 443)
            and not any(re.search(r"(?i)token|secret|key|signature|credential|password|auth", name)
                        for name, _ in parse_qsl(url.query)),
            "unsafe or unsupported public source locator")
    return value


def basename(value):
    return unquote(urlsplit(value).path).rstrip("/").rsplit("/", 1)[-1]


def read_sources(path, country):
    raw = path.read_bytes()
    sources, identities = {}, set()
    for doc in json.loads(raw)["documents"]:
        sha = doc["sha256"]
        country_ok = doc.get("country") == country
        ids, row = read_sources_row(doc)
        source_id = row["source_id"]
        identity = basename(source_id)
        require(country_ok and HEX.fullmatch(sha) and sha not in sources
                and identity and identity not in identities, "invalid or duplicate selected source")
        identities.add(identity)
        sources[sha] = (ids, row)
    return sources, digest(raw)


def read_sources_row(doc):
    country = doc.get("country")
    if True:
        sha = doc["sha256"]
        ids = {clean_metadata(doc[key]) for key in ("document_id", "filing_id", "source_id") if doc.get(key)}
        source_id = doc.get("document_id") or doc.get("filing_id") or doc["source_id"]
        identity = basename(source_id)
        locator = next((doc[k] for k in ("official_url", "source_url", "index_url", "retrieved_from", "capture_url")
                        if doc.get(k)), None)
        if locator:
            public_url(locator)
            ids.add(locator)
        if "://" in source_id:
            public_url(source_id)
        doc_type = doc.get("document_type") or doc.get("form")
        if not doc_type and country == "BR":
            match = re.match(r"DOC_(REGUL|ANEXO|APENDICE)_", identity)
            if match:
                doc_type = {"REGUL": "Regulamento", "ANEXO": "Anexo", "APENDICE": "Apêndice"}[match[1]]
        return ids, {
            "source_id": source_id, "source_sha256": sha,
            "country": country, "language": LANGUAGES[country],
            "category": clean_metadata(doc["category"]),
            "document_type": clean_metadata(doc_type) if doc_type else None,
            "source_format": clean_metadata(doc["format"]),
            "source_url": locator, "reuse_terms": clean_metadata(doc["reuse_terms"]) if doc.get("reuse_terms") else None,
            "markdown_name": None, "markdown_sha256": None, "status": "held",
        }


@dataclass
class Release:
    active: Path
    root: Path
    inputs: dict
    counts: dict
    rows: list
    retired: tuple = ()

    def ready(self, country):
        return (row for row in self.rows if row["country"] == country and row["status"] == "ready")

    def check_inputs(self):
        require(self.active.resolve(strict=True) == self.root
                and all(file_info(path)["sha256"] == sha for path, sha in self.inputs.values()),
                "sealed inputs changed during verification")


def load_release(args):
    root = args.active.resolve(strict=True)
    status_path = root / "status.json"
    status_raw, qa_raw, seal = status_path.read_bytes(), args.qa.read_bytes(), args.qa_seal.read_bytes()
    status_sha, qa_sha = digest(status_raw), digest(qa_raw)
    require(status_sha == args.expect_status_sha256 and qa_sha == args.expect_qa_sha256,
            "active status or QA differs from the approved hash")
    require(re.fullmatch(rb"[0-9a-f]{64} [ *]status\.json\r?\n?", seal)
            and seal[:64].decode() == status_sha, "QA seal does not bind the active status")

    expected = json.loads(args.expect_counts.read_bytes()) if args.expect_counts else DEFAULT_COUNTS
    require(set(expected) == set(LANGUAGES), "expected counts must cover BR and US")
    inputs = {"status": (status_path, status_sha), "qa": (args.qa, qa_sha), "qa_seal": (args.qa_seal, digest(seal))}
    sources = {}
    for country, path in (("BR", args.br_manifest), ("US", args.us_manifest)):
        docs, sha = read_sources(path, country)
        require(not any(row["source_sha256"] in docs for _, row in sources.values()), "duplicate original across countries")
        sources.update({f"{country}:{key}": doc for key, doc in docs.items()})
        inputs[f"sources_{country.lower()}"] = (path, sha)
        categories = expected[country]["categories"]
        require(set(categories) == set(EXPANDED_CATEGORIES[country])
                and all(type(n) is int and n > 0 for n in categories.values())
                and type(expected[country]["ready"]) is int and expected[country]["ready"] > 0,
                "invalid expected categories or accepted count")
        require(Counter(row["category"] for _, row in docs.values()) == categories, f"{country} category counts differ from expectation")

    status, qa = json.loads(status_raw), json.loads(qa_raw)
    require(status["schema"] == "incremental-filing-markdown-v1"
            and qa["schema"] == "markdown-attrition-audit-v2", "unsupported status or QA schema")
    filings = status["filings"]
    require(len(filings) == len(sources) and {item["key"] for item in filings} == sources.keys(),
            "active status and source selection do not cover identical originals")
    ready = {}
    names = set()
    for item in filings:
        ids, row = sources[item["key"]]
        country, sha = row["country"], row["source_sha256"]
        require(item.get("source_sha256", sha) == sha and item.get("country", country) == country,
                "active status source mapping mismatch")
        require(item["status"] in {"ready", "incomplete"}, "unsupported filing status")
        if item["status"] == "incomplete":
            continue
        source_id = item["source_id"]
        clean_metadata(source_id)
        if "://" in source_id:
            public_url(source_id)
        require(source_id in ids and item.get("source_sha256") == sha and item["pages"]
                and all(page["status"] == "ready" for page in item["pages"]), "ready filing lacks valid source or page mapping")
        # Naming convention of build_markdown.py without importing its extraction dependencies.
        safe_id = re.sub(r"[^A-Za-z0-9._-]+", "_", source_id).strip("._")[:100] or "filing"
        name = f"{country.lower()}-{safe_id}-{sha[:12]}.md"
        require(item["markdown"] == f"filings/{name}" and name not in names
                and HEX.fullmatch(item["markdown_sha256"]), "invalid canonical Markdown name or hash")
        names.add(name)
        row.update(source_id=source_id, status="ready", markdown_name=name, markdown_sha256=item["markdown_sha256"])
        ready[item["key"]] = source_id

    waiting = len(filings) - len(ready)
    require(status["ready"] == len(ready) and status["incomplete"] == waiting
            and status["status"] == ("incomplete" if waiting else "ready"), "active totals disagree")
    required_qa = {"pass": len(ready), "ready_audited": len(ready), "waiting": waiting, "flagged": 0, "read_errors": 0}
    require(all(qa["counts"].get(k) == n for k, n in required_qa.items()), "QA totals disagree or contain findings")
    records = qa["records"]
    require(len(records) == len(ready)
            and all(record["status"] == "pass" and not record["reasons"] for record in records)
            and {f"{r['country']}:{r['source_sha256']}": r["source_id"] for r in records} == ready,
            "QA coverage or source mapping differs from the accepted filings")

    retired = []
    if getattr(args, "retired", None):
        raw_retired = args.retired.read_bytes()
        inputs["retired"] = (args.retired, digest(raw_retired))
        active_shas = {row["source_sha256"] for _, row in sources.values()}
        for item in json.loads(raw_retired)["documents"]:
            sha = item["sha256"]
            require(HEX.fullmatch(sha) and sha not in active_shas and item.get("country") in LANGUAGES
                    and HEX.fullmatch(item.get("substitute_sha256", "")) and item["substitute_sha256"] in active_shas
                    and item.get("holds_evidence"), "invalid retired held source")
            _, row = read_sources_row(item)
            row.update(status="retired_held", substitute_source_sha256=item["substitute_sha256"],
                       holds_evidence=clean_metadata(item["holds_evidence"]))
            retired.append(row)
        require(len({row["source_sha256"] for row in retired}) == len(retired), "duplicate retired source")
        retired.sort(key=lambda row: (row["country"], row["category"], row["source_id"]))
    rows = sorted((row for _, row in sources.values()), key=lambda row: (row["country"], row["category"], row["source_id"]))
    require(len({(row["country"], basename(row["source_id"])) for row in rows}) == len(rows),
            "duplicate source identity after applying canonical Markdown IDs")
    counts = {}
    for country in LANGUAGES:
        accepted = sum(row["status"] == "ready" for row in rows if row["country"] == country)
        require(accepted == expected[country]["ready"], f"{country} accepted count differs from expectation")
        categories = expected[country]["categories"]
        counts[country] = {"ready": accepted, "held": sum(categories.values()) - accepted, "categories": categories}
    return Release(args.active, root, inputs, counts, rows, tuple(retired))


def markdown_bytes(release, row):
    path = release.root / "filings" / row["markdown_name"]
    require(path.is_file() and path.resolve(strict=True) == path,
            f"missing or unsafe Markdown file {path.name}")
    raw = path.read_bytes()
    header = f"<!-- {row['country']} | {row['source_id']} | {row['source_sha256']} -->\n\n".encode("utf-8")
    require(raw.startswith(header) and raw[len(header):].strip() and digest(raw) == row["markdown_sha256"],
            f"canonical Markdown contents or hash disagree for {path.name}")
    value = raw.decode("utf-8")
    require("\0" not in value and not SENSITIVE_TEXT.search(value), "Markdown contains restricted content")
    return raw


def readme(release):
    summary = "\n".join(f"| {country} | {info['ready']} | {info['held']} |" for country, info in release.counts.items())
    return f"""# Fund Terms Review Markdown

| Country | Accepted Markdown | Held sources |
| --- | ---: | ---: |
{summary}

Only accepted filings appear in the country Parquet files. The separate
[inventory](inventory.jsonl) records all selected sources, including those held
for source fidelity. The [manifest](manifest.json) gives the QA and source pins
and upload file digests. Each row retains its original source ID, source SHA-256
and public locator where supplied. Sources are Brazilian CVM filings and U.S.
SEC EDGAR filings. Private working corpus for source review. Any public
redistribution requires a rights review. Reviewed task labels are pending.
U.S. filings support transfer evaluation.

## Read or recover the original Markdown

Open either [BR/PT](accepted-br-pt.parquet) or [US/EN](accepted-us-en.parquet).
Download the Parquet file from this same revision and filter by source ID.
Writing UTF-8 bytes preserves the exact emitted Markdown, including line endings.

```python
from hashlib import sha256
from pathlib import Path
import pyarrow.parquet as pq

table = pq.read_table("accepted-br-pt.parquet", filters=[("source_id", "=", "YOUR_SOURCE_ID")])
for row in table.to_pylist():
    raw = row["markdown"].encode("utf-8")
    assert sha256(raw).hexdigest() == row["markdown_sha256"]
    with Path(row["markdown_name"]).open("xb") as output:
        output.write(raw)
```
""".encode("utf-8")


def inventory(release):
    return b"".join(json_bytes(row) for row in (*release.rows, *release.retired))


def manifest(package, release):
    return json_bytes({
        "schema": "fund-terms-accepted-markdown-v1",
        "input_sha256": {name: sha for name, (_, sha) in release.inputs.items()},
        "counts": release.counts, "partitions": PARTITIONS,
        "files": {name: file_info(package / name) for name in PAYLOADS},
    })


def verify(package, release):
    require({path.name for path in package.iterdir()} == set(FILES)
            and all((package / name).is_file() and not (package / name).is_symlink() for name in FILES),
            "unexpected release files")
    expected_manifest = manifest(package, release)
    require((package / "manifest.json").read_bytes() == expected_manifest
            and (package / "inventory.jsonl").read_bytes() == inventory(release)
            and (package / "README.md").read_bytes() == readme(release), "release manifest, inventory or README disagrees")
    for country, name in PARTITIONS.items():
        with pq.ParquetFile(package / name, page_checksum_verification=True) as parquet:
            require(parquet.schema_arrow == ARROW_SCHEMA and parquet.metadata.num_rows == release.counts[country]["ready"],
                    f"{country} Parquet schema or row count disagrees")
            actual = (row for batch in parquet.iter_batches(batch_size=16) for row in batch.to_pylist())
            for row, decoded in zip(release.ready(country), actual, strict=True):
                require(all(decoded[key] == row[key] for key in META)
                        and decoded["markdown"].encode("utf-8") == markdown_bytes(release, row),
                        f"{country} Parquet row differs from sealed Markdown")
    release.check_inputs()
    return digest(expected_manifest)


def pack(package, release):
    require(not package.exists(), "package destination already exists")
    package.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=package.parent, prefix=".markdown-") as tmp:
        staged = Path(tmp) / "package"
        staged.mkdir()
        for country, name in PARTITIONS.items():
            with pq.ParquetWriter(staged / name, ARROW_SCHEMA, compression="zstd", write_page_checksum=True) as writer:
                accepted = release.ready(country)
                while rows := list(islice(accepted, 16)):
                    records = [
                        {**{key: row[key] for key in META}, "markdown": markdown_bytes(release, row).decode("utf-8")}
                        for row in rows
                    ]
                    writer.write_table(pa.Table.from_pylist(records, schema=ARROW_SCHEMA))
        (staged / "README.md").write_bytes(readme(release))
        (staged / "inventory.jsonl").write_bytes(inventory(release))
        (staged / "manifest.json").write_bytes(manifest(staged, release))
        result = verify(staged, release)
        staged.rename(package)
    return result


class Hub:
    def __init__(self, cache):
        # HF_DEBUG emits cURL diagnostics. Keep authentication inside the SDK.
        os.environ.pop("HF_DEBUG", None)
        from huggingface_hub import HfApi, get_token
        if not get_token():
            raise ReleaseError("private Hugging Face credential is missing")
        self.api = HfApi(endpoint=HUB)
        self.cache = cache

    def info(self, revision=None):
        info = self.api.dataset_info(REPO, revision=revision, token=True)
        require(info.private is True and re.fullmatch(r"[0-9a-f]{40}", info.sha or "")
                and (revision is None or info.sha == revision), "private pinned dataset verification failed")
        return info

    def download(self, revision, name):
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(repo_id=REPO, repo_type="dataset", filename=name, revision=revision,
                                    endpoint=HUB, token=True, force_download=True, cache_dir=self.cache))

    def commit(self, head, changes):
        from huggingface_hub import CommitOperationAdd
        operations = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=path) for name, path in changes.items()]
        return self.api.create_commit(REPO, repo_type="dataset", operations=operations, token=True,
                                      parent_commit=head, commit_message="Add verified Fund Terms Markdown").oid


def regulatory(hub, info):
    paths = {item.rfilename for item in info.siblings}
    results = {}
    for name, (count, sha) in REG_FILES.items():
        path = REG_PREFIX + name
        if path not in paths:
            results[name] = {"status": "missing"}
            continue
        raw = hub.download(info.sha, path).read_bytes()
        rows = len(raw.splitlines()) if count is not None else None
        results[name] = {"status": "verified" if digest(raw) == sha and rows == count else "different",
                         "rows": rows, "sha256": digest(raw)}
    return {"revision": info.sha, "files": results, "tree": f"{HUB}/datasets/{REPO}/tree/{info.sha}/regulatory-alerts"}


def routing_restore(info, state, stage):
    paths = {item.rfilename for item in info.siblings}
    missing = [name for name, item in state["files"].items() if name.startswith("routing/") and item["status"] == "missing"]
    changes = {}
    if missing:
        require(all(item["status"] != "different" for name, item in state["files"].items()
                    if name.startswith("routing/")), "existing Regulatory Alerts routing content differs")
        for name in (*missing, REG_NOTICE):
            if REG_PREFIX + name in paths:
                continue
            raw = (REG_LOCAL / name).read_bytes()
            require(digest(raw) == (REG_NOTICE_SHA if name == REG_NOTICE else REG_FILES[name][1]),
                    "local Regulatory Alerts routing artifact differs from approved bytes")
            target = stage / Path(name).name
            target.write_bytes(raw)
            changes[REG_PREFIX + name] = target
    return changes


def publish(hub, package, release, restore_routing=False):
    with TemporaryDirectory(prefix="fund-terms-upload-") as tmp:
        stage = Path(tmp)
        for name in FILES:
            path = package / name
            require(path.is_file() and not path.is_symlink(), "missing or unsafe package file")
            shutil.copyfile(path, stage / name)
        content_sha = verify(stage, release)
        prefix = f"{PREFIX}/{content_sha}/"
        info = hub.info()
        reg_status = regulatory(hub, info)
        changes = routing_restore(info, reg_status, stage) if restore_routing else {}
        paths = {item.rfilename for item in info.siblings}
        for name in FILES:
            destination = prefix + name
            if destination in paths:
                require(file_info(hub.download(info.sha, destination)) == file_info(stage / name),
                        "existing content-addressed file differs")
            else:
                changes[destination] = stage / name
        release.check_inputs()
        revision = hub.commit(info.sha, changes) if changes else info.sha
        require(re.fullmatch(r"[0-9a-f]{40}", revision or ""), "upload failed to return a pinned revision")
        pinned = hub.info(revision)
        for name in FILES:
            path = hub.download(revision, prefix + name)
            require(file_info(path) == file_info(stage / name), "pinned Fund Terms file hash or size differs")
            country = next((country for country, part in PARTITIONS.items() if part == name), None)
            if country:
                with pq.ParquetFile(path) as parquet:
                    require(parquet.metadata.num_rows == release.counts[country]["ready"], "pinned country row count differs")
                    row = next(parquet.iter_batches(batch_size=1)).to_pylist()[0]
                    require(digest(row["markdown"].encode("utf-8")) == row["markdown_sha256"],
                            "pinned Markdown sample differs")
        for destination, path in changes.items():
            if destination.startswith(REG_PREFIX):
                require(file_info(hub.download(revision, destination)) == file_info(path), "pinned routing file differs")
        hub.info()
        base = f"{HUB}/datasets/{REPO}"
        return {"revision": revision, "private": True, "counts": release.counts, "manifest_sha256": content_sha,
                "tree": f"{base}/tree/{revision}/{prefix.rstrip('/')}",
                "download": {name: f"{base}/resolve/{revision}/{prefix}{name}" for name in FILES},
                "regulatory": reg_status if not restore_routing else regulatory(hub, pinned)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("pack", "verify", "publish"):
        sub = commands.add_parser(command)
        for arg in ("active", "br-manifest", "us-manifest", "qa", "qa-seal", "package"):
            sub.add_argument("--" + arg, type=Path, required=True)
        sub.add_argument("--retired", type=Path, help="JSON of held originals retired in favour of substitutes (kept in the inventory)")
        sub.add_argument("--expect-status-sha256", required=True)
        sub.add_argument("--expect-qa-sha256", required=True)
        sub.add_argument("--expect-counts", type=Path, help="JSON with BR/US keys, each with a ready count and categories count map")
        if command == "publish":
            sub.add_argument("--restore-missing-routing", action="store_true",
                             help="Include checksum-verified local BBRC routing files missing from the private repo")
    commands.add_parser("check-regulatory", help="Verify the existing files at HEAD and the documented Regulatory Alerts pin")
    args = parser.parse_args(argv)
    if args.command == "check-regulatory":
        with TemporaryDirectory(prefix="regulatory-hf-") as cache:
            hub = Hub(cache)
            from huggingface_hub.errors import RevisionNotFoundError

            result = {"current": regulatory(hub, hub.info())}
            try:
                result["documented"] = regulatory(hub, hub.info(REG_REVISION))
            except RevisionNotFoundError:
                result["documented"] = {"status": "missing", "revision": REG_REVISION}
    else:
        release = load_release(args)
        if args.command == "publish":
            with TemporaryDirectory(prefix="markdown-hf-") as cache:
                result = publish(Hub(cache), args.package, release, args.restore_missing_routing)
        else:
            check = pack if args.command == "pack" else verify
            result = {"manifest_sha256": check(args.package, release), "counts": release.counts}
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        if isinstance(exc, ReleaseError):
            message = str(exc)
        else:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            message = type(exc).__name__ + (f" (HTTP {status})" if status else "")
        raise SystemExit(f"publish_markdown: {message}") from None
