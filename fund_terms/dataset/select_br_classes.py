"""Select a reproducible sample of Brazilian fund classes for Fund Terms Review.

Two local CVM snapshots feed the selector, both latin-1 and semicolon-separated:

* a registry ZIP holding ``registro_fundo.csv`` and ``registro_classe.csv``,
  joined on ``ID_Registro_Fundo``;
* the event-filing index CSV, used only to decide which class CNPJs are
  directly eligible for the review date range.

Selection rules (fixed, no tuning):

* one group per stratum, capped at ``per_group`` classes;
* a class CNPJ that occurs more than once anywhere in ``registro_classe.csv``
  is ambiguous and every such row is dropped, even outside eligible families;
* CNPJ ``00832435000100`` is the pilot, so the pilot class, its fund and every
  sibling class under the pilot's fund are dropped;
* ``Tipo_Classe`` must be exactly ``Classes de Cotas de Fundos FIF`` with
  ``Classificacao`` in the four FIF strata, or exactly
  ``Classes de Cotas de Fundos FII``/``FIDC``/``FIP`` for the other three;
* within a stratum, managers and then classes inside each manager are ordered
  by SHA-256 of a salted value, and one class per manager is taken per round,
  skipping a candidate whose fund already supplied a class to this stratum.

Only the Python standard library is used and nothing touches the network.

Usage::

    python select_br_classes.py --registry registro.zip --index eventual.csv \\
        --start 2026-01-01 --end 2026-11-27 [--per-group 100]
"""

import argparse
import codecs
import csv
import hashlib
import io
import json
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import PurePosixPath
from urllib.parse import urlsplit

__all__ = ["select_classes"]

ORDER_SALT = "fund-terms-2026-12-03-v1/"
PILOT_CNPJ = "00832435000100"

STRATA = ("Renda Fixa", "Ações", "Multimercado", "Cambial", "FII", "FIDC", "FIP")
ANNEX = {
    "Renda Fixa": "I",
    "Ações": "I",
    "Multimercado": "I",
    "Cambial": "I",
    "FII": "III",
    "FIDC": "II",
    "FIP": "IV",
}

FIF_TYPE = "Classes de Cotas de Fundos FIF"
SUFFIX_TYPES = {
    "Classes de Cotas de Fundos FII": "FII",
    "Classes de Cotas de Fundos FIDC": "FIDC",
    "Classes de Cotas de Fundos FIP": "FIP",
}

DOCUMENT_TYPES = {"REGUL FDO", "SGF ANEXO", "SGF APENDICE"}
DOCUMENT_EXTENSIONS = (".pdf", ".docx")
OFFICIAL_HOSTS = ("web.cvm.gov.br", "cvmweb.cvm.gov.br")


def normalise_cnpj(value):
    """Return a 14-digit CNPJ string, keeping leading zeros, or ``""``."""
    text = value if isinstance(value, str) else str(value or "")
    digits = text.replace(".", "").replace("/", "").replace("-", "")
    return digits if len(digits) == 14 and digits.isascii() and digits.isdigit() else ""


def _clean(value):
    return (value or "").strip()


def _order_key(value):
    return hashlib.sha256((ORDER_SALT + value).encode("utf-8")).hexdigest()


def _stratum(tipo_classe, classificacao):
    """Map a class type and classification to a stratum, or ``None``."""
    tipo = tipo_classe
    if tipo == FIF_TYPE:
        return classificacao if classificacao in STRATA[:4] else None
    return SUFFIX_TYPES.get(tipo)


def _decode(data):
    if data.startswith(codecs.BOM_UTF8):
        return data.decode("utf-8-sig")
    return data.decode("latin-1")


def _read_table(archive, filename):
    """Read one semicolon CSV member as a list of header-keyed rows."""
    with archive.open(filename) as stream:
        data = stream.read()
    return list(csv.DictReader(io.StringIO(_decode(data), newline=""), delimiter=";"))


def _registry_records(registry_zip_path):
    """Flatten the class table, joining each class to its fund row."""
    with zipfile.ZipFile(registry_zip_path) as archive:
        funds = defaultdict(list)
        for row in _read_table(archive, "registro_fundo.csv"):
            funds[row["ID_Registro_Fundo"]].append(row)
        classes = _read_table(archive, "registro_classe.csv")

    records = []
    for row in classes:
        matches = funds[row["ID_Registro_Fundo"]]
        parents = {normalise_cnpj(fund["CNPJ_Fundo"]) for fund in matches}
        parent = parents.pop() if len(parents) == 1 else ""
        # Several register rows may name co-managers for the same parent.
        # One reproducible rotation key is sufficient for sampling.
        managers = sorted({fund["Gestor"].strip() for fund in matches if fund["Gestor"].strip()})
        administrators = sorted({fund["Administrador"].strip() for fund in matches if fund["Administrador"].strip()})
        manager = next(iter(managers or administrators), parent)
        structure = row.get("Forma_Condominio") or ""
        records.append({
            "cnpj": normalise_cnpj(row.get("CNPJ_Classe")),
            "parent": parent,
            "stratum": _stratum(row.get("Tipo_Classe"), row.get("Classificacao")),
            "manager": manager,
            "structure": structure,
        })
    return records


def _round_robin(rows, stratum, cap):
    """Take at most one class per manager per round, one fund per stratum."""
    by_manager = defaultdict(list)
    for row in rows:
        by_manager[row["manager"]].append(row)

    managers = sorted(by_manager, key=_order_key)
    queues = {name: sorted(by_manager[name], key=lambda row: _order_key(row["cnpj"]))
              for name in managers}
    positions = {name: 0 for name in managers}

    chosen, parents = [], set()
    while len(chosen) < cap:
        took = False
        for name in managers:
            if len(chosen) >= cap:
                break
            queue = queues[name]
            index = positions[name]
            while index < len(queue):
                candidate = queue[index]
                index += 1
                if candidate["parent"] in parents:
                    continue
                chosen.append({
                    "cnpj": candidate["cnpj"],
                    "parent_cnpj": candidate["parent"],
                    "stratum": stratum,
                    "manager": candidate["manager"],
                    "structure": candidate["structure"],
                    "annex": ANNEX[stratum],
                })
                parents.add(candidate["parent"])
                took = True
                break
            positions[name] = index
        if not took:
            break
    return chosen


def select_classes(registry_zip_path, eligible_cnpjs, per_group=100):
    """Select up to ``per_group`` classes per stratum from a registry ZIP.

    ``eligible_cnpjs`` holds class CNPJs that are directly eligible; only those
    exact CNPJs can be selected. Returns a list of dicts ordered by stratum and
    then by round-robin pick order.
    """
    per_group = int(per_group)
    if per_group <= 0:
        raise ValueError("per_group must be positive")

    if isinstance(eligible_cnpjs, str):
        eligible_cnpjs = [eligible_cnpjs]
    eligible = {normalise_cnpj(value) for value in eligible_cnpjs} - {""}

    records = _registry_records(registry_zip_path)
    counts = Counter(row["cnpj"] for row in records if row["cnpj"])
    duplicated = {cnpj for cnpj, count in counts.items() if count > 1}

    pilot_parents = {row["parent"] for row in records
                     if row["parent"]
                     and (row["cnpj"] == PILOT_CNPJ or row["parent"] == PILOT_CNPJ)}
    pilot_family = pilot_parents | {PILOT_CNPJ}

    groups = {stratum: [] for stratum in STRATA}
    for row in records:
        if not row["cnpj"] or not row["parent"] or not row["stratum"]:
            continue
        if row["cnpj"] in duplicated:
            continue
        if row["cnpj"] in pilot_family or row["parent"] in pilot_family:
            continue
        if row["cnpj"] not in eligible:
            continue
        groups[row["stratum"]].append(row)

    selected = []
    for stratum in STRATA:
        selected.extend(_round_robin(groups[stratum], stratum, per_group))
    return selected


def _index_date(value):
    text = _clean(value)
    if not text:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        pass
    try:
        return datetime.strptime(text[:10], "%d/%m/%Y").date()
    except ValueError:
        return None


def _document_name(row):
    name = _clean(row.get("NM_ARQ"))
    if name:
        return name
    link = _clean(row.get("LINK_ARQ"))
    return PurePosixPath(urlsplit(link).path).name if link else ""


def _eligible_cnpjs(index_path, start, end):
    """Read the daily index and keep directly eligible class CNPJs."""
    eligible = set()
    with open(index_path, "rb") as stream:
        reader = csv.DictReader(io.StringIO(_decode(stream.read()), newline=""),
                                delimiter=";")
        if reader.fieldnames:
            reader.fieldnames = [_clean(name) for name in reader.fieldnames]
        for row in reader:
            received = _index_date(row.get("DT_RECEB"))
            if received is None or received < start or received > end:
                continue
            if _clean(row.get("TP_DOC")).upper() not in DOCUMENT_TYPES:
                continue
            link = _clean(row.get("LINK_ARQ"))
            try:
                parsed = urlsplit(link)
                if (parsed.scheme.lower() != "https"
                        or parsed.hostname not in OFFICIAL_HOSTS
                        or parsed.username is not None or parsed.password is not None
                        or parsed.port not in (None, 443)):
                    continue
            except ValueError:
                continue
            if not _document_name(row).lower().endswith(DOCUMENT_EXTENSIONS):
                continue
            cnpj = normalise_cnpj(row.get("CNPJ_FUNDO_CLASSE")
                                  or row.get("CNPJ_FUNDO"))
            if cnpj:
                eligible.add(cnpj)
    return eligible


def _positive_int(text):
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("expected an integer, got {!r}".format(text))
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Select Brazilian fund classes for Fund Terms Review.")
    parser.add_argument("--registry", required=True,
                        help="ZIP with registro_fundo.csv and registro_classe.csv")
    parser.add_argument("--index", required=True,
                        help="CVM event-filing index CSV")
    parser.add_argument("--start", required=True, type=date.fromisoformat,
                        help="first DT_RECEB date, inclusive (YYYY-MM-DD)")
    parser.add_argument("--end", required=True, type=date.fromisoformat,
                        help="last DT_RECEB date, inclusive (YYYY-MM-DD)")
    parser.add_argument("--per-group", type=_positive_int, default=100,
                        help="maximum classes per stratum (default: 100)")
    args = parser.parse_args(argv)
    if args.start > args.end:
        parser.error("--start must not be after --end")

    eligible = _eligible_cnpjs(args.index, args.start, args.end)
    selected = select_classes(args.registry, eligible, per_group=args.per_group)
    json.dump(selected, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
