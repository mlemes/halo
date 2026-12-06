#!/usr/bin/env python3
"""Stage a provisional U.S.-only local input manifest for downstream processing.

This is deliberately not a released dataset.  It reuses the approved
``balance_documents`` candidate loader, strategy overlay, conflict filter,
fund rotation, SHA-256 verification, hard-link staging and manifest schema.  A
working selection is capped at 125 originals per expanded U.S. category; a
scarce category contributes only its usable originals (currently Other = 53),
so the expected total is 928 and 72 target slots remain unfilled.

The output keeps the normal release file layout and document fields, but marks
the whole selection as working/provisional and release-ineligible.  The
existing release quota and publisher guards are not changed; the publisher
must continue to reject this manifest.

Usage::

    PYTHONDONTWRITEBYTECODE=1 python3 dataset/prepare_local_inputs.py \
        --batch BATCH --output BATCH/balanced/us-local-input \
        --us-strategy-map dataset/us_interval_strategy_evidence.json \
        --us-extra BATCH/balanced/us-extra/manifest.json \
        --us-extra BATCH/balanced/country-1000/us-extra/manifest.json \
        --us-extra BATCH/balanced/country-1000/us-expanded/manifest.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

try:  # Support both package imports and standalone script execution.
    from . import balance_documents as balance
except ImportError:  # pragma: no cover - exercised by the standalone CLI
    import balance_documents as balance

DEFAULT_TARGET = 125
WORKING_MODE = "working-provisional"
WORKING_STATUS = "working-provisional"


def _positive_int(text):
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("expected an integer, got %r" % text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def select_working_inputs(records, categories, target=DEFAULT_TARGET,
                          us_strategy_map=None):
    """Select at most ``target`` usable originals in every category.

    Unlike ``select_balanced`` a scarce category does not cap the other
    categories, and unlike ``select_exact`` the quotas need not be equal.  The
    existing conflict filter, stable salted ordering and fund rotation still
    do all selection work, so the result is reproducible and duplicate-free.
    """
    target = balance._positive_target(target)
    categories = balance._categories(categories)
    if us_strategy_map is not None:
        records = balance.apply_us_strategy_map(records, us_strategy_map,
                                                categories)
    prepared, ambiguous = balance._prepare(records, categories,
                                           allow_empty=True)
    quotas = {category: min(target, len(prepared[category]))
              for category in categories}
    selected = []
    for category in categories:
        selected.extend(balance._rotate(prepared[category], quotas[category]))
    selected.sort(key=lambda row: (
        balance._order_key(balance._sha(row["sha256"])),
        balance._stable(row["category"]),
        balance._stable(row["fund_id"]),
        balance._stable(row["document_id"]),
    ))
    if len({balance._sha(row["sha256"]) for row in selected}) != len(selected):
        raise ValueError("working selection contains duplicate filing digests")
    if len({balance._text(row["document_id"]) for row in selected}) != len(selected):
        raise ValueError("working selection contains duplicate filing identities")
    return selected, prepared, quotas, ambiguous


def _annotate_register_category(batch, records, mapping):
    """Add the frozen-register label for rows moved by the dated overlay."""
    if mapping is None:
        return
    register, ambiguous = balance._us_register(
        batch / "sources" / "us-funds.html",
        balance.US_CATEGORIES + ("Alternative Funds of Funds",))
    for row in records:
        cik, filed = balance._row_cik(row), balance._filing_date(row)
        if any(rule["cik"] == cik and filed and rule["from"] <= filed
               and (rule["through"] is None or filed <= rule["through"])
               for rule in mapping["rules"]):
            row["register_category"] = (
                "Ambiguous in frozen register" if cik in ambiguous
                else register.get(cik, "Outside frozen register"))


def prepare_local_inputs(batch, output, target=DEFAULT_TARGET, us_extras=(),
                         us_strategy_map=None):
    """Materialize a deterministic provisional U.S. local input directory.

    The returned manifest and ``documents.csv`` use the normal Step 2 field and
    path schema.  Source bytes are hard-linked only after their declared
    SHA-256 and size have been checked against the read-only batch.
    """
    target = balance._positive_target(target)
    batch = Path(batch).resolve()
    output = Path(output).resolve()
    if not batch.is_dir():
        raise ValueError("--batch is not a directory: %s" % batch)
    archive = (batch / "us" / "filings").resolve()
    try:
        output.relative_to(archive)
    except ValueError:
        pass
    else:
        raise ValueError("output must not be inside the read-only archive %s"
                         % archive)

    categories = balance.EXPANDED_US_CATEGORIES
    mapping, map_path = (None, None)
    if us_strategy_map is not None:
        mapping, map_path = balance._strategy_map_source(
            us_strategy_map, batch, categories)
    map_provenance = (balance._strategy_map_provenance(mapping, map_path, batch)
                      if mapping is not None else None)

    records, source = balance._load_us(batch, categories,
                                       strategy_map=mapping)
    for extra in us_extras:
        records.extend(balance._load_extra(
            balance._resolve_input(extra, batch), batch, categories, source,
            strategy_map=mapping))
    _annotate_register_category(batch, records, mapping)

    selected, prepared, quotas, ambiguous = select_working_inputs(
        records, categories, target, us_strategy_map=None)
    total = len(selected)

    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".us-local-input-",
                                  dir=str(output.parent)))
    try:
        documents = []
        for row in selected:
            row["_country"] = "US"
            source_path, actual, size = balance._verify_source(batch, row)
            fmt = balance._format_of(row.get("format"), row["source_path"])
            relative = balance._output_path("US", row["category"], actual, fmt)
            destination = stage / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.link(source_path, destination)
            documents.append(balance._manifest_document(
                batch, row, size, relative))

        counts = balance._scan_counts(stage, "US", categories)
        if counts != quotas:
            raise ValueError("materialized U.S. counts differ from the working "
                             "quotas: %r != %r" % (counts, quotas))
        materialized = sum(counts.values())
        if materialized != total:
            raise ValueError("working selection produced %d of %d requested "
                             "filings" % (materialized, total))

        remaining = {category: max(0, target - counts[category])
                     for category in categories}
        remaining_total = sum(remaining.values())
        full_target = len(categories) * target
        info = {
            "mode": WORKING_MODE,
            "status": WORKING_STATUS,
            "selection_status": WORKING_STATUS,
            "provisional": True,
            "release_eligible": False,
            "release_ineligible": True,
            "categories": list(categories),
            "availability": {category: len(prepared[category])
                             for category in categories},
            "counts": counts,
            "category_counts": dict(counts),
            "quota": target,
            "target": target,
            "target_per_category": target,
            "category_quotas": dict(quotas),
            "category_targets": {category: target for category in categories},
            "remaining": remaining,
            "remaining_by_category": dict(remaining),
            "remaining_total": remaining_total,
            "full_target": full_target,
            "distinct_originals": materialized,
            "total": materialized,
            "files": "US",
            "sources": source,
            "excluded_multi_category_sha256": sorted(ambiguous),
        }
        info["taxonomy_edition"] = balance.TAXONOMY_EDITION_EXPANDED
        info["taxonomy"] = {
            "edition": balance.TAXONOMY_EDITION_EXPANDED,
            "expanded": True,
            "categories": list(categories),
        }
        if map_provenance is not None:
            info["us_strategy_map"] = {
                key: map_provenance[key]
                for key in ("version", "path", "sha256", "rule_count")}

        documents.sort(key=lambda item: (
            item["country"], item["category"], item["sha256"],
            item["fund_id"] or "", item["document_id"] or ""))
        manifest = {
            "schema": "balanced-document-release",
            "schema_version": 1,
            "mode": WORKING_MODE,
            "status": WORKING_STATUS,
            "selection_status": WORKING_STATUS,
            "provisional": {
                "status": WORKING_STATUS,
                "release_eligible": False,
                "release_ineligible": True,
                "target_per_category": target,
                "full_target": full_target,
                "selected_total": materialized,
                "remaining_total": remaining_total,
                "remaining_by_category": dict(remaining),
                "reason": ("Working local-processing input only; not a released "
                           "or completed U.S. dataset. Category quotas are "
                           "intentionally uneven and the publisher guard should "
                           "reject this manifest."),
            },
            "release_eligible": False,
            "release_ineligible": True,
            "release_blockers": [
                "working/provisional selection",
                "uneven category quotas",
                "%d target slots remain unfilled" % remaining_total,
            ],
            "target": target,
            "target_per_category": target,
            "full_target": full_target,
            "categories": {"US": list(categories)},
            "quotas": {"US": materialized},
            "category_quotas": {"US": dict(quotas)},
            "counts": {"US": dict(counts)},
            "availability": {"US": dict(info["availability"])},
            "remaining": {"US": dict(remaining)},
            "remaining_total": remaining_total,
            "totals": {"US": materialized},
            "countries": {"US": info},
            "US": info,
            "sources": {"US": source},
            "documents": documents,
            "taxonomy_edition": balance.TAXONOMY_EDITION_EXPANDED,
            "expanded_categories": True,
            "taxonomy": {
                "edition": balance.TAXONOMY_EDITION_EXPANDED,
                "expanded": True,
                "categories": {"US": list(categories)},
            },
        }
        if map_provenance is not None:
            manifest["us_strategy_map"] = map_provenance

        manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2,
                                     sort_keys=True) + "\n").encode("utf-8")
        (stage / "manifest.json").write_bytes(manifest_bytes)
        balance._write_csv(stage / "documents.csv", documents)
        balance._commit(stage, output)
        return json.loads(manifest_bytes)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


# Short alias for callers that prefer the operation name used by the CLI.
build_local_inputs = prepare_local_inputs


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Stage a provisional U.S.-only local input manifest "
                    "(expected 928 originals: 125 in seven categories and "
                    "53 Other). Not a release.")
    parser.add_argument("--batch", required=True, type=Path,
                        help="read-only batch containing us/filings and sources")
    parser.add_argument("--output", required=True, type=Path,
                        help="new local-input directory (identical output is retained)")
    parser.add_argument("--target", type=_positive_int, default=DEFAULT_TARGET,
                        help="working cap per expanded U.S. category (default: 125)")
    parser.add_argument("--us-strategy-map", type=Path, default=None,
                        metavar="JSON",
                        help="dated proven CIK/strategy reassignment map")
    parser.add_argument("--us-extra", action="append", default=[],
                        metavar="MANIFEST",
                        help="optional U.S. extra manifest (repeatable)")
    args = parser.parse_args(argv)
    try:
        manifest = prepare_local_inputs(
            args.batch, args.output, args.target, args.us_extra,
            args.us_strategy_map)
    except (OSError, ValueError) as error:
        print("error: %s" % error, file=sys.stderr)
        return 1
    print(json.dumps({
        "output": str(args.output),
        "mode": manifest["mode"],
        "status": manifest["status"],
        "target_per_category": manifest["target_per_category"],
        "counts": manifest["counts"]["US"],
        "total": manifest["totals"]["US"],
        "remaining_total": manifest["remaining_total"],
        "release_eligible": manifest["release_eligible"],
        "release_ineligible": manifest["release_ineligible"],
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
