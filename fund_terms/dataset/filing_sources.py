"""Read the CVM annual index, EDGAR submissions history and filing exhibit lists."""

import csv
import io
import json
import re
from collections import defaultdict
from datetime import date
from html.parser import HTMLParser
from pathlib import PurePosixPath
from urllib.parse import parse_qs, unquote, urljoin, urlsplit

REUSE = "Fund-authored text. Redistribution rights unverified."
CVM_ROLES = {"REGUL FDO": "fund_regulation", "SGF ANEXO": "class_annex", "SGF APENDICE": "subclass_appendix"}

# Actual labels in the official CVM registry for the Annex V fundo de índice
# (ETF) family.  CVM Resolution 175 Annex V is the ETF/fundo de índice annex;
# the registry encodes it as a FIIM fund and a FIIM class.  Classification must
# use these fields only: ordinary FIF equity or fixed-income funds that track an
# index have Tipo_Classe "Classes de Cotas de Fundos FIF" and stay excluded even
# when their name or Indicador_Desempenho mentions an index.
CVM_ETF_FUND_TYPE = "FIIM"
CVM_ETF_CLASS_TYPE = "Classes de Cotas de Fundos FIIM"


def is_cvm_etf_registration(class_type, fund_type):
    """Return True only for the official FIIM ETF registry family.

    ``class_type`` is ``registro_classe.csv:Tipo_Classe`` and ``fund_type`` is
    the joined ``registro_fundo.csv:Tipo_Fundo``.  No name, benchmark, ANBIMA
    label or performance indicator is consulted.
    """
    return (str(class_type or "").strip() == CVM_ETF_CLASS_TYPE
            and str(fund_type or "").strip() == CVM_ETF_FUND_TYPE)


REGISTRATIONS = {"N-2", "N-2/A", "N-2ASR", "N-2MEF", "486APOS", "486BPOS", "486BXT", "POS AMI", "POS 8C"}
PROSPECTUSES = {"497", "497/A"}
SEC_COLUMNS = ("accessionNumber", "filingDate", "form", "primaryDocument")


def fund_id(value, market):
    raw = str(value).strip()
    if market == "BR":
        value = re.sub(r"[./-]", "", raw)
        if re.fullmatch(r"[0-9]{14}", value):
            return value
    elif re.fullmatch(r"[0-9]{1,10}", raw) and int(raw):
        return raw.zfill(10)
    raise ValueError(f"invalid {market} fund identifier {raw!r}")


def cvm_reader(data):
    encoding = "utf-8-sig" if data.startswith(b"\xef\xbb\xbf") else "latin-1"
    return csv.DictReader(io.TextIOWrapper(io.BytesIO(data), encoding=encoding, newline=""), delimiter=";")


def check_cvm(data):
    names = set(cvm_reader(data).fieldnames or [])
    if not {"DT_RECEB", "TP_DOC", "LINK_ARQ"} <= names or not {"CNPJ_FUNDO_CLASSE", "CNPJ_FUNDO"} & names:
        raise ValueError("unrecognized CVM filing index columns")


def discover_cvm(store, wanted, start, end):
    docs = []
    for year in range(start.year, end.year + 1):
        url = f"https://dados.cvm.gov.br/dados/FI/DOC/EVENTUAL/DADOS/eventual_fi_{year}.csv"
        index, data = store.acquire("indexes", {"official_url": url, "kind": "cvm_annual"}, validate=check_cvm)
        if data is None:
            continue
        for row in cvm_reader(data):
            cnpj = row.get("CNPJ_FUNDO_CLASSE") or row.get("CNPJ_FUNDO") or ""
            identifier = re.sub(r"[./-]", "", cnpj.strip())
            kind = row["TP_DOC"].strip()
            if identifier not in wanted or kind not in CVM_ROLES:
                continue
            try:
                filed = date.fromisoformat(row["DT_RECEB"].strip())
            except ValueError:
                store.errors(url, f"invalid CVM receipt date for {cnpj}: {row['DT_RECEB']!r}")
                continue
            if not start <= filed <= end:
                continue
            link = (row.get("LINK_ARQ") or "").strip()
            name = row.get("NM_ARQ") or PurePosixPath(urlsplit(link).path).name or row.get("ID_DOC")
            doc = {"jurisdiction": "BR", "fund_id": identifier, "filing_id": name,
                   "class_id": identifier if kind != "REGUL FDO" else None,
                   "subclass_id": row.get("ID_SUBCLASSE") or None, "id_doc": row.get("ID_DOC") or None,
                   "document_type": kind, "role": CVM_ROLES[kind], "filed_on": filed.isoformat(),
                   "document_date": row.get("DT_COMPTC") or None, "effective_on": None,
                   "official_url": link or None, "index_url": url, "index_sha256": index["sha256"],
                   "parent_filing_id": None, "reuse_terms": REUSE}
            if not name or not link:
                doc["discovery_issue"] = "CVM record lacks a document identifier or LINK_ARQ"
            elif urlsplit(link).hostname not in {"web.cvm.gov.br", "cvmweb.cvm.gov.br"}:
                doc["discovery_issue"] = "CVM document link is outside its filing service"
            docs.append(doc)

    by_date = defaultdict(list)
    for doc in docs:
        by_date[doc["fund_id"], doc["filed_on"], doc["document_type"]].append(doc["filing_id"])
    for doc in docs:
        parent_type = {"SGF ANEXO": "REGUL FDO", "SGF APENDICE": "SGF ANEXO"}.get(doc["document_type"])
        parents = set(by_date[doc["fund_id"], doc["filed_on"], parent_type]) - {None}
        if len(parents) == 1:
            doc["parent_filing_id"] = parents.pop()
            doc["link_evidence"] = "unique parent type with matching CVM identifier and receipt date"
    return docs


def check_columns(columns):
    if not isinstance(columns, dict) or any(not isinstance(columns.get(k), list) for k in SEC_COLUMNS):
        raise ValueError("missing EDGAR submissions columns")
    length = len(columns["accessionNumber"])
    if any(len(column) != length for column in columns.values() if isinstance(column, list)):
        raise ValueError("misaligned EDGAR submissions columns")
    if "fileNumber" in columns and not isinstance(columns["fileNumber"], list):
        raise ValueError("invalid EDGAR registration file numbers")
    return columns


def check_history(data, cik):
    root = json.loads(data)
    if not isinstance(root, dict) or fund_id(root.get("cik", ""), "US") != cik:
        raise ValueError("EDGAR submissions history belongs to a different or unknown CIK")
    filings = root.get("filings")
    if not isinstance(filings, dict) or not isinstance(filings.get("files"), list):
        raise ValueError("missing EDGAR history shard listing")
    check_columns(filings.get("recent"))


def archive_link(base, href):
    """Constrain an index link (including an inline-XBRL viewer link) to its own accession."""
    if not href:
        raise ValueError("missing filing or exhibit link")
    url = urljoin(base, href)
    parts = urlsplit(url)
    if parts.hostname == "www.sec.gov" and parts.path in {"/ix", "/ixviewer/doc/action"}:
        nested = parse_qs(parts.query).get("doc", [""])[0]
        url = urljoin(base, nested)
        parts = urlsplit(url)
    directory = urlsplit(base).path.rsplit("/", 1)[0] + "/"
    path = unquote(parts.path)
    if (parts.scheme != "https" or parts.netloc != "www.sec.gov" or not path.startswith(directory)
            or not path[len(directory):] or any(p in {"", ".", ".."} for p in path[len(directory):].split("/"))
            or "\\" in path):
        raise ValueError("link outside the filing's EDGAR archive directory")
    return url


def discover_sec(store, cik, start, end):
    base = "https://data.sec.gov/submissions/"
    url = f"{base}CIK{cik}.json"
    meta, data = store.acquire("indexes", {"kind": "edgar_submissions", "official_url": url},
                               validate=lambda b: check_history(b, cik))
    if data is None:
        return []
    filings = json.loads(data)["filings"]
    sources = [(meta, filings["recent"])]
    for shard in filings["files"]:
        try:
            if not isinstance(shard, dict):
                raise ValueError("invalid EDGAR history shard descriptor")
            if shard.get("filingFrom") and date.fromisoformat(shard["filingFrom"]) > end:
                continue
            if shard.get("filingTo") and date.fromisoformat(shard["filingTo"]) < start:
                continue
            name = shard.get("name") or ""
            if not re.fullmatch(rf"CIK{cik}-submissions-[0-9]+\.json", name):
                raise ValueError(f"invalid EDGAR history shard {name!r}")
        except (TypeError, ValueError) as exc:
            store.errors(url, exc)
            continue
        info, data = store.acquire("indexes", {"kind": "edgar_history", "official_url": base + name},
                                   validate=lambda b: check_columns(json.loads(b)))
        if data is not None:
            sources.append((info, json.loads(data)))

    docs = {}
    for index, columns in sources:
        numbers = columns.get("fileNumber")
        for i, form in enumerate(columns["form"]):
            if form not in REGISTRATIONS | PROSPECTUSES:
                continue
            accession = columns["accessionNumber"][i]
            try:
                filed = date.fromisoformat(columns["filingDate"][i])
                if filed > end:
                    continue
                if not isinstance(accession, str) or not re.fullmatch(r"[0-9]{10}-[0-9]{2}-[0-9]{6}", accession):
                    raise ValueError(f"invalid EDGAR accession {accession!r}")
            except (TypeError, ValueError) as exc:
                store.errors(index["official_url"], exc)
                continue
            directory = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/"
            index_url = directory + accession + "-index.htm"
            doc = {"jurisdiction": "US", "fund_id": cik, "class_id": None, "filing_id": accession,
                   "document_type": form, "filed_on": filed.isoformat(), "effective_on": None,
                   "role": "prospectus" if form in PROSPECTUSES else "registration_statement",
                   "file_number": (numbers[i] or None) if numbers else None,
                   "related_filing_id": None, "index_url": index["official_url"], "index_sha256": index["sha256"],
                   "filing_index": {"official_url": index_url}, "reuse_terms": REUSE}
            try:
                doc["official_url"] = archive_link(index_url, columns["primaryDocument"][i])
            except (ValueError, TypeError) as exc:
                doc.update(official_url=None, discovery_issue=str(exc))
            docs.setdefault(accession, doc)

    # Do not assign a predecessor by CIK alone or break a same-day tie arbitrarily.
    registrations = defaultdict(list)
    for doc in docs.values():
        if doc["file_number"] and doc["document_type"] in REGISTRATIONS:
            registrations[doc["file_number"]].append(doc)
    for doc in docs.values():
        if doc["document_type"] == "N-2":
            continue
        prior = [p for p in registrations[doc["file_number"]] if p["filed_on"] < doc["filed_on"]]
        if prior:
            last = max(p["filed_on"] for p in prior)
            latest = [p for p in prior if p["filed_on"] == last]
            if len(latest) == 1:
                doc["related_filing_id"] = latest[0]["filing_id"]
                doc["link_evidence"] = "preceding registration in retrieved history with the same EDGAR file number"
    return [doc for doc in docs.values() if doc["filed_on"] >= start.isoformat()]


class _EdgarIndexParser(HTMLParser):
    """Small tolerant parser for EDGAR ``tableFile`` document tables."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables = []
        self._table = None
        self._row = None
        self._cell = None
        self._anchor = None

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        attributes = {key.lower(): value for key, value in attrs}
        if tag == "table":
            self._table = {"attrs": attributes, "rows": []}
            self.tables.append(self._table)
            self._row = None
            self._cell = None
            self._anchor = None
        elif tag == "tr" and self._table is not None:
            self._row = []
        elif tag in {"td", "th"} and self._row is not None:
            self._cell = {"tag": tag, "text": [], "anchors": []}
            self._row.append(self._cell)
        elif tag == "a" and self._cell is not None:
            self._anchor = {
                "href": attributes.get("href"),
                "text": [],
            }
            self._cell["anchors"].append(self._anchor)
        elif tag == "br" and self._cell is not None:
            self._cell["text"].append(" ")

    def handle_data(self, data):
        if self._cell is None:
            return
        self._cell["text"].append(data)
        if self._anchor is not None:
            self._anchor["text"].append(data)

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag == "a":
            self._anchor = None
        elif tag in {"td", "th"}:
            self._cell = None
            self._anchor = None
        elif tag == "tr":
            if self._table is not None and self._row is not None:
                self._table["rows"].append(self._row)
            self._row = None
            self._cell = None
            self._anchor = None
        elif tag == "table":
            self._table = None
            self._row = None
            self._cell = None
            self._anchor = None


def _cell_text(cell):
    return " ".join("".join(cell.get("text") or []).split())


def exhibits(document, index_bytes):
    """Extract repurchase/prospectus exhibits and account for the remaining indexed files."""
    parser = _EdgarIndexParser()
    parser.feed(index_bytes.decode("utf-8", errors="replace"))
    parser.close()
    base = document["filing_index"]["official_url"]
    primary = urlsplit(document["official_url"] or "").path
    selected, others = [], []
    primary_found = False
    for table in parser.tables:
        rows = table["rows"]
        if not rows:
            continue
        labels = [_cell_text(cell).casefold() for cell in rows[0]]
        if not {"description", "document", "type"} <= set(labels):
            continue
        for cells in rows[1:]:
            if len(cells) < len(labels):
                raise ValueError("incomplete row in EDGAR filing index")
            row = dict(zip(labels, cells))
            description = _cell_text(row["description"])
            kind = _cell_text(row["type"])
            cell = row["document"]
            name = _cell_text(cell)
            href = next((a["href"] for a in cell["anchors"] if a["href"]), None)
            try:
                url = archive_link(base, href)
                issue = None
            except ValueError as exc:
                url, issue = None, str(exc)
            if url and urlsplit(url).path == primary:
                primary_found = True
                continue
            if not kind and "complete submission text file" in description.casefold():
                continue
            if not re.search(r"repurchas|redemption|redeem|tender|prospectus|statement of additional information",
                             f"{description} {name} {kind}", re.I):
                others.append({"name": name, "type": kind, "description": description,
                               "reason": "outside selector; review opaque exhibit descriptions separately"})
                continue
            exhibit = {k: document.get(k) for k in ("jurisdiction", "fund_id", "class_id", "filing_id",
                                                      "filed_on", "effective_on", "reuse_terms")}
            exhibit.update(role="exhibit", parent_filing_id=document["filing_id"], attachment_id=name or description,
                           document_type=kind, description=description, official_url=url, index_url=base)
            if issue:
                exhibit["discovery_issue"] = issue
            selected.append(exhibit)
    if not primary_found and document["official_url"]:
        raise ValueError("EDGAR filing index has no document-table entry for the primary filing")
    return selected, others
