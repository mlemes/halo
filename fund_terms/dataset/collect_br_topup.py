#!/usr/bin/env python3
"""Top up Brazilian raw-document supply to a per-category capacity.

This is a narrowly scoped companion to ``dataset/balance_documents.py`` and
``dataset/collect_currency_filings.py``.  It reads the existing read-only batch
(registry, annual CVM indexes, ``br-diverse`` and its prior extra manifests),
measures availability with the *same* byte/identity rules as the normalizer,
and acquires only the missing official CVM originals into a separate output
tree.  New files are PDF/DOCX regulator, class-annex or subclass-appendix
receipts.  No prior release or input is overwritten.

The default edition has the seven legacy categories.  ``--include-etf`` opts
into an eighth, ``ETF``, whose official registry family is the Annex V fundo de
índice labels ``Tipo_Fundo=FIIM`` and
``Tipo_Classe=Classes de Cotas de Fundos FIIM``.  This classification comes
from those registry fields alone, never from a fund name, benchmark or
``Indicador_Desempenho``; ordinary FIF equity/fixed-income index trackers are
therefore excluded.

Usage::

    python3 collect_br_topup.py --batch BATCH --out BATCH/balanced/br-topup \
        --module dataset --target 143 --plan
    python3 collect_br_topup.py --batch BATCH --out BATCH/balanced/br-topup \
        --module dataset --target 143 --include-etf

``--out`` must be inside ``--batch`` so every ``local_path`` in the top-up
manifest stays relative to the batch and can be passed directly as
``balance_documents.py --br-extra BATCH/balanced/br-topup/manifest.json``.

Plan mode reads local cached registry/indexes only and never touches the
network.  Acquisition mode contacts only public CVM hosts, serially, with the
existing 1.05-second interval and retry policy.  Re-running resumes.
"""

import argparse
import hashlib
import json
import sys
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

REGISTRY_URL = "https://dados.cvm.gov.br/dados/FI/CAD/DADOS/registro_fundo_classe.zip"
REGISTRY_SHA256 = "f248b29c9e896fad5cd450f377ecc4ea5de94e2192c772be3f3d0b23e282418d"
INDEX_URL = "https://dados.cvm.gov.br/dados/FI/DOC/EVENTUAL/DADOS/eventual_fi_%d.csv"
START_2026 = date(2026, 1, 1)
END_2026 = date(2026, 11, 27)
HISTORICAL_YEARS = (2025, 2024, 2023, 2022)
PILOT_CNPJ = "00832435000100"
INPUT_ROOTS = ("br-diverse", "us", "br", "sources")
PROTECTED_OUTPUTS = ("balanced/active", "balanced/br-extra", "balanced/us-extra")

# Local target order keeps the legacy edition independent of later selector
# changes.  ETF is appended only when --include-etf is explicit.
LEGACY_CATEGORIES = ("Renda Fixa", "Ações", "Multimercado", "Cambial",
                     "FII", "FIDC", "FIP")
ETF_CATEGORY = "ETF"


@dataclass(frozen=True)
class ClassInfo:
    class_id: str
    parent: str
    registered: date
    status: str
    manager: str
    name: str
    stratum: str
    fund_type: str = ""
    class_type: str = ""
    fund_registration_id: str = ""
    class_registration_id: str = ""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def read_json(path):
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None


def load_modules(module_dir):
    module_dir = str(Path(module_dir).resolve())
    if module_dir not in sys.path:
        sys.path.insert(0, module_dir)
    import balance_documents
    import collect_currency_filings
    import select_br_classes
    store, sources = collect_currency_filings.load_module(module_dir)
    return balance_documents, collect_currency_filings, select_br_classes, store, sources


def protected_path(path, batch):
    try:
        relative = path.resolve().relative_to(batch.resolve())
    except ValueError:
        return True
    parts = relative.parts
    if not parts:
        return True
    if parts[0] in INPUT_ROOTS:
        return True
    for protected in PROTECTED_OUTPUTS:
        root = Path(protected).parts
        if parts[:len(root)] == root or root[:len(parts)] == parts:
            return True
    return False


def target_categories(include_etf):
    """Return the local target list; legacy callers still get exactly seven."""
    return LEGACY_CATEGORIES + ((ETF_CATEGORY,) if include_etf else ())


def default_extras(batch):
    active = read_json(batch / "balanced" / "active" / "manifest.json")
    extras = []
    if isinstance(active, dict):
        rows = ((active.get("sources") or {}).get("BR") or {}).get("extras") or []
        for row in rows:
            if isinstance(row, dict) and isinstance(row.get("manifest"), str):
                extras.append((batch / row["manifest"]).resolve())
    if not extras:
        candidate = batch / "balanced" / "br-extra" / "manifest.json"
        if candidate.is_file():
            extras.append(candidate.resolve())
    result = []
    for path in extras:
        if path.is_file() and path not in result:
            result.append(path)
    return result


def scan_manifest_indexes(batch, store, sha_to_paths):
    """Return url->hashes and the registry/index rows visible in the batch."""
    url_to_shas, registry_rows, registered = defaultdict(set), [], {}
    for manifest in [batch / "manifest.json", *sorted(batch.glob("*/manifest.json")),
                     *sorted(batch.glob("*/*/manifest.json")),
                     *sorted(batch.glob("*/*/*/manifest.json"))]:
        if not manifest.is_file():
            continue
        payload = read_json(manifest)
        if not isinstance(payload, dict):
            continue
        for row in payload.get("indexes") or []:
            if not isinstance(row, dict):
                continue
            url, sha = row.get("official_url"), row.get("sha256")
            if isinstance(url, str) and isinstance(sha, str) and store.HASH.fullmatch(sha):
                url_to_shas[url].add(sha)
                rel = row.get("local_path")
                if isinstance(rel, str) and not Path(rel).is_absolute() and ".." not in Path(rel).parts:
                    for root in (batch, manifest.parent):
                        candidate = (root / rel).resolve()
                        if candidate.is_relative_to(batch) and candidate.is_file():
                            sha_to_paths[sha].append(candidate)
                if row.get("kind") == "cvm_registration":
                    registry_rows.append({"row": row, "root": manifest.parent})
                if row.get("kind") in {"cvm_registration", "cvm_annual"}:
                    registered[url] = sha
    return url_to_shas, registry_rows, registered


def find_registry(batch, out, store, registry_rows, sha_to_paths):
    candidates = [batch / "sources" / "registro_fundo_classe.zip",
                  out / "indexes" / "registry.zip"]
    for path in sha_to_paths.get(REGISTRY_SHA256, ()):
        candidates.append(path)
    for entry in registry_rows:
        row = entry.get("row") or {}
        rel = row.get("local_path")
        if isinstance(rel, str):
            candidates.append((entry["root"] / rel).resolve())
            candidates.append((batch / rel).resolve())
    for path in candidates:
        try:
            if path.is_file() and file_digest(path) == REGISTRY_SHA256:
                return path
        except OSError:
            continue
    return None


def build_classes(registry_path, select, cvm, sources=None):
    """Flatten the pinned registry; retain one unambiguous class per CNPJ.

    ETF recognition uses the official registry family only.  The actual labels
    in the attached snapshot are ``Tipo_Fundo=FIIM`` and
    ``Tipo_Classe=Classes de Cotas de Fundos FIIM`` (CVM 175 Annex V fundos de
    índice).  A FIF class that merely follows an index stays in its ordinary
    Renda Fixa/Ações/etc. stratum and can never enter the ETF edition.
    """
    with zipfile.ZipFile(registry_path) as archive:
        classes = select._read_table(archive, "registro_classe.csv")
        funds = select._read_table(archive, "registro_fundo.csv")
    by_id = defaultdict(list)
    for fund in funds:
        by_id[fund.get("ID_Registro_Fundo", "")].append(fund)

    counts = Counter(select.normalise_cnpj(row.get("CNPJ_Classe")) for row in classes)
    ambiguous = {cnpj for cnpj, count in counts.items() if cnpj and count > 1}
    etf_fund_type = getattr(sources, "CVM_ETF_FUND_TYPE", "FIIM")
    etf_class_type = getattr(sources, "CVM_ETF_CLASS_TYPE",
                             "Classes de Cotas de Fundos FIIM")
    is_etf = getattr(sources, "is_cvm_etf_registration", None)
    if is_etf is None:
        def is_etf(class_type, fund_type):
            return class_type == etf_class_type and fund_type == etf_fund_type

    flattened = []
    for row in classes:
        cnpj = select.normalise_cnpj(row.get("CNPJ_Classe"))
        if not cnpj:
            continue
        matches = by_id.get(row.get("ID_Registro_Fundo", ""), [])
        parents = {select.normalise_cnpj(fund.get("CNPJ_Fundo")) for fund in matches}
        parents.discard("")
        parent = next(iter(parents)) if len(parents) == 1 else ""
        fund_types = {(fund.get("Tipo_Fundo") or "").strip() for fund in matches}
        fund_types.discard("")
        fund_type = next(iter(fund_types)) if len(fund_types) == 1 else ""
        class_type = (row.get("Tipo_Classe") or "").strip()
        stratum = select._stratum(class_type, row.get("Classificacao"))
        if is_etf(class_type, fund_type):
            stratum = ETF_CATEGORY
        managers = sorted({(fund.get("Gestor") or "").strip()
                           for fund in matches if (fund.get("Gestor") or "").strip()})
        administrators = sorted({(fund.get("Administrador") or "").strip()
                                 for fund in matches
                                 if (fund.get("Administrador") or "").strip()})
        manager = next(iter(managers or administrators), parent)
        flattened.append({
            "class_id": cnpj,
            "parent": parent,
            "stratum": stratum,
            "registered": cvm.parse_iso(row.get("Data_Registro")),
            "status": (row.get("Situacao") or "").strip(),
            "manager": manager,
            "name": (row.get("Denominacao_Social") or "").strip(),
            "fund_type": fund_type,
            "class_type": class_type,
            "fund_registration_id": (row.get("ID_Registro_Fundo") or "").strip(),
            "class_registration_id": (row.get("ID_Registro_Classe") or "").strip(),
        })

    pilot_family = {PILOT_CNPJ}
    for row in flattened:
        if row["class_id"] == PILOT_CNPJ or row["parent"] == PILOT_CNPJ:
            pilot_family.add(row["class_id"])
            pilot_family.add(row["parent"])
    pilot_family.discard("")

    result = {}
    for row in flattened:
        if row["class_id"] in ambiguous or not row["parent"] or not row["stratum"]:
            continue
        if row["class_id"] in pilot_family or row["parent"] in pilot_family:
            continue
        if row["registered"] is None or "cancel" in row["status"].casefold():
            continue
        result[row["class_id"]] = ClassInfo(
            row["class_id"], row["parent"], row["registered"], row["status"],
            row["manager"], row["name"], row["stratum"], row["fund_type"],
            row["class_type"], row["fund_registration_id"],
            row["class_registration_id"])
    return result


def current_records(balance, batch, extras, out_manifest, source, categories):
    base, base_source = balance._load_br(batch)
    records = list(base)
    seen = {path.resolve() for path in extras}
    for path in extras:
        records.extend(balance._load_extra(path, batch, categories, base_source))
    if out_manifest.is_file():
        records.extend(balance._load_extra(out_manifest, batch, categories, base_source))
    return records, base_source, seen


def availability(balance, records, categories):
    # An opted-in category legitimately starts empty, so availability measures
    # zero rather than failing before the ETF registry/index scan can supply it.
    prepared, ambiguous = balance._prepare(records, categories, allow_empty=True)
    return prepared, ambiguous


def index_url(year):
    return INDEX_URL % year


def cached_index(year, batch, out, state, store, sources, cvm, sha_to_paths,
                 url_to_shas, pins):
    url = index_url(year)
    known = set(url_to_shas.get(url, ()))
    if pins.get(url):
        known.add(pins[url])
    for row in state.get("indexes") or []:
        if isinstance(row, dict) and row.get("official_url") == url:
            if isinstance(row.get("sha256"), str):
                known.add(row["sha256"])
    data, sha, path = cvm.find_cached(known, sha_to_paths, store)
    if data is None:
        for row in state.get("indexes") or []:
            rel = row.get("local_path") if isinstance(row, dict) else None
            if row.get("official_url") != url or not isinstance(rel, str):
                continue
            for base in (batch, out):
                candidate = (base / rel).resolve()
                try:
                    if candidate.is_file() and file_digest(candidate) == row.get("sha256"):
                        data, sha = candidate.read_bytes(), row["sha256"]
                        break
                except OSError:
                    continue
            if data is not None:
                break
    if data is None:
        return None, None
    sources.check_cvm(data)
    return {"official_url": url, "sha256": sha}, list(sources.cvm_reader(data))


def acquire_index(year, batch, out, state, store, sources, cvm, client, sha_to_paths,
                  url_to_shas, pins):
    url = index_url(year)
    expected = pins.get(url)
    row, data = cvm.resolve_index(
        year, expected, batch, out, state, store, sources, client, url_to_shas, sha_to_paths)
    return row, list(sources.cvm_reader(data))


def candidates(rows, classes, categories, index_row, year, existing_urls,
               existing_hashes, known_shas, cvm, select):
    result, seen = [], set()
    for raw in rows:
        cnpj = select.normalise_cnpj(raw.get("CNPJ_FUNDO_CLASSE") or raw.get("CNPJ_FUNDO"))
        info = classes.get(cnpj)
        if info is None or info.stratum not in categories:
            continue
        cand = cvm.make_candidate(raw, info, index_row["official_url"],
                                  index_row["sha256"], year)
        if cand is None or cand.url in existing_urls or cand.url in seen:
            continue
        hint = known_shas.get(cand.url)
        if hint and hint in existing_hashes:
            continue
        seen.add(cand.url)
        result.append(cand)
    return result


def order_candidates(cands, parent_counts):
    """One candidate per parent per round; unrepresented parents first."""
    groups = defaultdict(list)
    for cand in cands:
        groups[cand.parent].append(cand)
    for parent in groups:
        groups[parent].sort(key=lambda cand: (
            not cand.current, not cand.active, -date.fromisoformat(cand.filed_on).toordinal(),
            cand.url))
    families = set(groups)
    while families:
        parent = min(families, key=lambda item: (
            parent_counts.get(item, 0), not groups[item][0].active,
            groups[item][0].manager.casefold(), item))
        cand = groups[parent].pop(0)
        parent_counts[parent] = parent_counts.get(parent, 0) + 1
        if not groups[parent]:
            families.remove(parent)
        yield cand


def new_parent_supply(cands, represented):
    return len({cand.parent for cand in cands if cand.parent not in represented})


def acquire_candidate(cand, category, selected_shas, used_hashes, existing_urls,
                      known_shas, sha_to_paths, out, batch, store, client, cvm,
                      info=None, registry_sha=None):
    if cand.url in existing_urls:
        return "duplicate", None
    hint = known_shas.get(cand.url)
    if hint and hint in selected_shas:
        return "duplicate", None
    data = None
    if hint:
        data, sha, _ = cvm.find_cached({hint}, sha_to_paths, store)
        if data is not None:
            try:
                cvm.validate_document(data, cand.fmt)
            except (ValueError, RuntimeError):
                data = None
    if data is None:
        data, retrieved_from = client.get(cand.url)
        sha = digest(data)
    else:
        retrieved_from = cand.url
    if sha in selected_shas:
        return "duplicate", None
    categories = used_hashes.get(sha, set())
    if categories - {category}:
        return "ambiguous", None
    cvm.validate_document(data, cand.fmt)
    store.validate_body(cand.url, data)
    cvm.materialise(data, sha, out, store)
    row = {
        "category": category,
        "jurisdiction": "BR",
        "regulator": "CVM",
        "fund_id": cand.parent,
        "class_id": cand.class_id,
        "document_id": cand.url,
        "sha256": sha,
        "local_path": cvm.local_path(batch, out / "objects" / sha),
        "official_url": cand.url,
        "retrieved_from": retrieved_from,
        "filed_on": cand.filed_on,
        "format": cand.fmt,
        "index_url": cand.index_url,
        "index_sha256": cand.index_sha256,
        "registry_sha256": registry_sha,
        "registry_fund_type": info.fund_type if info else None,
        "registry_class_type": info.class_type if info else None,
        "registry_fund_registration_id": (info.fund_registration_id
                                          if info else None),
        "registry_class_registration_id": (info.class_registration_id
                                           if info else None),
        "retrieved_on": datetime.now(timezone.utc).date().isoformat(),
    }
    return "added", row


def add_registry(state, data, out, batch, store):
    sha = digest(data)
    if sha != REGISTRY_SHA256:
        raise ValueError("official registry SHA-256 changed: %s" % sha)
    target = out / "objects" / sha
    store.atomic_write(target, data)
    row = {
        "kind": "cvm_registration",
        "official_url": REGISTRY_URL,
        "sha256": sha,
        "bytes": len(data),
        "local_path": target.relative_to(batch).as_posix(),
        "retrieved_from": REGISTRY_URL,
        "retrieved_on": datetime.now(timezone.utc).date().isoformat(),
    }
    state["indexes"] = [r for r in state.get("indexes") or []
                        if not (r.get("official_url") == REGISTRY_URL
                                and r.get("sha256") == sha)]
    state["indexes"].append(row)


def save_manifest(state, path, store, status, availability_counts, target, metadata):
    state = dict(state)
    state.update(metadata)
    state["status"] = status
    state["target"] = target
    state["category_counts"] = availability_counts
    state["verified_distinct"] = len({row["sha256"] for row in state.get("documents") or []
                                      if isinstance(row, dict)})
    store.atomic_write(path, (json.dumps(state, ensure_ascii=False, indent=2) + "\n").encode())


def plan_payload(balance, prepared, target, classes, rows_by_year, categories,
                 current_urls, current_hashes, known_shas, cvm, select):
    counts = {category: len(prepared[category]) for category in categories}
    deficits = {category: max(0, target - counts[category])
                for category in categories}
    represented = {category: Counter(row["fund_id"] for row in prepared[category])
                   for category in categories}
    supply = {}
    by_category = defaultdict(list)
    for year, (index_row, rows) in rows_by_year.items():
        if index_row is None:
            continue
        for cand in candidates(rows, classes, categories, index_row, year,
                               current_urls, current_hashes, known_shas, cvm, select):
            by_category[classes[cand.class_id].stratum].append(cand)
    for category in categories:
        cands = by_category.get(category, [])
        supply[category] = None if not classes else {
            "candidate_documents": len(cands),
            "new_fund_candidates": new_parent_supply(cands, set(represented[category])),
        }
    return {
        "target": target,
        "availability": counts,
        "deficits": deficits,
        "planned_additions": sum(deficits.values()),
        "candidate_supply": supply,
        "indexes_loaded": {str(year): row["sha256"] if row else None
                           for year, (row, _) in rows_by_year.items()},
    }


def run(args):
    batch = Path(args.batch).resolve()
    out = Path(args.out).resolve()
    module = Path(args.module).resolve()
    if not batch.is_dir():
        raise SystemExit("--batch is not a directory: %s" % batch)
    if not module.is_dir():
        raise SystemExit("--module is not a directory: %s" % module)
    if args.target <= 0:
        raise SystemExit("--target must be positive")
    try:
        out.relative_to(batch)
    except ValueError:
        raise SystemExit("--out must be inside --batch so local_path stays relative")
    if protected_path(out, batch):
        raise SystemExit("--out must not be inside an input archive or prior active release")

    balance, cvm, select, store, sources = load_modules(module)
    categories = target_categories(args.include_etf)
    urllib.request.install_opener(urllib.request.build_opener(store.RegulatorRedirect))
    manifest_path = out / "manifest.json"
    if not args.plan:
        if out.exists() and any(out.iterdir()):
            existing = read_json(manifest_path)
            if not isinstance(existing, dict) or existing.get("schema") != "br-category-topup":
                raise SystemExit("--out must be empty or an existing top-up edition")
        if out.exists() and any(path.is_symlink() for path in out.rglob("*")):
            raise SystemExit("--out must not contain symlinked output paths")
        out.mkdir(parents=True, exist_ok=True)

    with (nullcontext() if args.plan else cvm.locked(out)):
        url_to_shas, sha_to_paths = cvm.scan_cache(batch, out, store)
        extra_url_to_shas, registry_rows, pins = scan_manifest_indexes(batch, store, sha_to_paths)
        for url, shas in extra_url_to_shas.items():
            url_to_shas[url].update(shas)

        state = (read_json(manifest_path) or {"documents": [], "indexes": [], "errors": []}
                 if args.plan else cvm.load_state(manifest_path, batch, out, sha_to_paths, store))
        if not args.plan:
            state["schema"] = "br-category-topup"
            cvm.save_state(manifest_path, state, store, state.get("status") or "running")

        extras = [Path(path).resolve() for path in (args.extra or [])]
        if not extras:
            extras = default_extras(batch)
        for extra in extras:
            if not extra.is_file():
                raise SystemExit("--extra manifest does not exist: %s" % extra)
        records, base_source, _ = current_records(balance, batch, extras, manifest_path,
                                                  sources, categories)
        prepared, ambiguous = availability(balance, records, categories)
        counts = {category: len(prepared[category]) for category in categories}
        deficits = {category: max(0, args.target - counts[category])
                    for category in categories}

        need = any(deficits.values())
        registry = (find_registry(batch, out, store, registry_rows, sha_to_paths)
                    if need else None)
        client = cvm.CvmClient(store.Downloader(None))
        if need and registry is None and not args.plan:
            data, retrieved_from = client.get(REGISTRY_URL)
            add_registry(state, data, out, batch, store)
            cvm.save_state(manifest_path, state, store, "running")
            registry = out / "objects" / digest(data)
        classes = build_classes(registry, select, cvm, sources) if registry else {}

        existing_urls = {row.get("official_url") for row in records if row.get("official_url")}
        used_hashes = defaultdict(set)
        for row in records:
            used_hashes[row["sha256"]].add(row["category"])
        known_shas = {url: next(iter(shas)) for url, shas in url_to_shas.items()
                      if len(shas) == 1}

        year_rows = {year: (None, []) for year in (2026, *HISTORICAL_YEARS)} if need else {}
        if classes and any(deficits.values()):
            years = [2026, *HISTORICAL_YEARS]
            for year in years:
                if args.plan:
                    index_row, rows = cached_index(
                        year, batch, out, state, store, sources, cvm, sha_to_paths,
                        url_to_shas, pins)
                    if index_row is None:
                        year_rows[year] = (None, [])
                        continue
                else:
                    try:
                        index_row, rows = acquire_index(
                            year, batch, out, state, store, sources, cvm, client,
                            sha_to_paths, url_to_shas, pins)
                        cvm.save_state(manifest_path, state, store, "running")
                    except Exception as exc:
                        cvm.record_error(state, index_url(year), exc)
                        cvm.save_state(manifest_path, state, store, "incomplete")
                        year_rows[year] = (None, [])
                        continue
                year_rows[year] = (index_row, rows)

        metadata = {
            "schema": "br-category-topup",
            "schema_version": 1,
            "source_note": "Official CVM originals only; no SEC, Firecrawl, LLM or paid calls.",
            "query": {
                "start_2026": START_2026.isoformat(),
                "end_2026": END_2026.isoformat(),
                "registry_sha256": REGISTRY_SHA256,
                "priority": "new parent funds before repeats; 2026 then older official indexes",
                "categories": list(categories),
            },
            "baseline_availability": counts,
            "excluded_multi_category_sha256": sorted(ambiguous),
            "extras_read": [path.relative_to(batch).as_posix()
                            if path.is_relative_to(batch) else str(path) for path in extras],
        }

        if args.plan:
            payload = plan_payload(balance, prepared, args.target, classes, year_rows,
                                   categories, existing_urls, set(used_hashes),
                                   known_shas, cvm, select)
            payload.update({"batch": str(batch), "out": str(out),
                            "registry": str(registry) if registry else None,
                            "deficits": deficits, "availability": counts})
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0

        if need and not classes:
            raise SystemExit("the pinned official registry is unavailable")

        query = metadata["query"]
        state["query"] = query
        state["baseline_availability"] = counts
        state["documents"] = [row for row in state.get("documents") or []
                              if isinstance(row, dict)
                              and row.get("category") in categories]
        save_manifest(state, manifest_path, store, "running", counts, args.target, metadata)

        selected_shas = {row["sha256"] for row in state["documents"]}
        selected_shas.update(row["sha256"] for row in records)
        represented = {category: Counter(row["fund_id"] for row in prepared[category])
                       for category in categories}
        all_candidates = defaultdict(list)
        for year, (index_row, rows) in year_rows.items():
            if index_row is None:
                continue
            for cand in candidates(rows, classes, categories, index_row, year,
                                   existing_urls, selected_shas, known_shas, cvm, select):
                all_candidates[classes[cand.class_id].stratum].append(cand)

        attempts = 0
        for category in categories:
            if deficits[category] <= 0:
                continue
            ordered = order_candidates(all_candidates[category], represented[category])
            for cand in ordered:
                if len(prepared[category]) >= args.target:
                    break
                if attempts >= args.max_attempts:
                    cvm.record_error(state, "attempt-limit", "stopped after %d attempts"
                                     % args.max_attempts)
                    break
                attempts += 1
                try:
                    outcome, row = acquire_candidate(
                        cand, category, selected_shas, used_hashes, existing_urls,
                        known_shas, sha_to_paths, out, batch, store, client, cvm,
                        classes.get(cand.class_id), REGISTRY_SHA256)
                except Exception as exc:
                    cvm.record_error(state, cand.url, exc)
                    save_manifest(state, manifest_path, store, "incomplete", counts,
                                  args.target, metadata)
                    print("FAILED %s: %s" % (cand.url, exc), file=sys.stderr, flush=True)
                    continue
                if outcome == "added":
                    state["documents"].append(row)
                    state["errors"] = [error for error in state.get("errors") or []
                                       if error.get("source") != cand.url]
                    selected_shas.add(row["sha256"])
                    used_hashes[row["sha256"]].add(category)
                    existing_urls.add(cand.url)
                    records.append({
                        "category": category,
                        "fund_id": row["fund_id"],
                        "document_id": row["document_id"],
                        "sha256": row["sha256"],
                        "official_url": row["official_url"],
                    })
                    prepared, ambiguous = availability(balance, records, categories)
                    counts = {name: len(prepared[name]) for name in categories}
                    save_manifest(state, manifest_path, store, "running", counts,
                                  args.target, metadata)
                    print("VERIFIED %s %d/%d %s" % (
                        category, counts[category], args.target, row["official_url"]),
                        flush=True)
                elif outcome == "ambiguous":
                    cvm.record_error(state, cand.url, "sha256 occurs in another category")
                    save_manifest(state, manifest_path, store, "running", counts,
                                  args.target, metadata)
                else:
                    save_manifest(state, manifest_path, store, "running", counts,
                                  args.target, metadata)
                if all(len(prepared[name]) >= args.target
                       for name in categories):
                    break
            if all(len(prepared[name]) >= args.target for name in categories):
                break

        # Re-verify every top-up object against its recorded digest and container.
        invalid = []
        for row in state["documents"]:
            path = (batch / row["local_path"]).resolve()
            try:
                data = path.read_bytes()
                if digest(data) != row["sha256"]:
                    raise ValueError("sha256 mismatch")
                cvm.validate_document(data, row.get("format"))
            except (OSError, ValueError, RuntimeError) as exc:
                invalid.append({"local_path": row["local_path"], "reason": str(exc)})
        if invalid:
            state["errors"] = [row for row in state.get("errors") or []
                               if row.get("source") != "verification"] + [{
                                   "source": "verification",
                                   "reason": "%d invalid object(s)" % len(invalid),
                                   "files": invalid[:20],
                               }]
            save_manifest(state, manifest_path, store, "incomplete", counts,
                          args.target, metadata)
            print("invalid top-up objects: %s" % json.dumps(invalid[:5]), file=sys.stderr)
            return 1

        complete = all(counts[name] >= args.target for name in categories)
        save_manifest(state, manifest_path, store, "complete" if complete else "incomplete",
                      counts, args.target, metadata)
        print(json.dumps({
            "status": "complete" if complete else "incomplete",
            "target": args.target,
            "availability": counts,
            "topup_documents": len(state["documents"]),
            "out": str(out),
            "manifest": str(manifest_path),
        }, ensure_ascii=False))
        return 0 if complete else 1


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Fill Brazilian per-category raw-document deficits with official CVM files.")
    parser.add_argument("--batch", required=True,
                        help="read-only batch root containing br-diverse and CVM sources")
    parser.add_argument("--out", required=True,
                        help="new top-up tree inside --batch (e.g. BATCH/balanced/br-topup)")
    parser.add_argument("--module", default=str(Path(__file__).resolve().parent / "dataset"),
                        help="dataset module with balance_documents.py, filing_store.py, filing_sources.py")
    parser.add_argument("--target", type=int, default=143,
                        help="minimum usable raw documents per BR category (default: 143)")
    parser.add_argument("--plan", action="store_true",
                        help="report availability, deficits and cached supply; no network or writes")
    parser.add_argument("--include-etf", action="store_true",
                        help="add the eighth ETF category (CVM registry FIIM family)")
    parser.add_argument("--extra", action="append", default=[],
                        help="existing extra manifest to count as current supply (repeatable)")
    parser.add_argument("--max-attempts", type=int, default=400,
                        help="hard cap on CVM document attempts (default: 400)")
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (OSError, ValueError) as error:
        print("error: %s" % error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
