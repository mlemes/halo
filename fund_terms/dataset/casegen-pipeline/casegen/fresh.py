"""Check fresh test items against frozen historical splits; see --help."""

from __future__ import annotations

import argparse
import re
from datetime import date
from pathlib import Path

from . import common

_HEX = re.compile(r"[0-9a-f]{64}\Z")


def _need(ok, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _ids(source) -> set[str]:
    if isinstance(source, (str, Path)):
        source = Path(source).read_text(encoding="utf-8").splitlines()
    values = [str(value).strip() for value in source if str(value).strip()]
    _need(
        values and len(values) == len(set(values)) and all(map(_HEX.fullmatch, values)),
        "ID list must be nonempty, unique, lowercase SHA256",
    )
    return set(values)


def _date(value) -> None:
    try:
        valid = date.fromisoformat(value).isoformat() == value
    except (TypeError, ValueError):
        valid = False
    _need(valid, f"invalid date: {value!r}")


def check(only, hist, assembled=False) -> None:
    fresh, old = _ids(only), _ids(hist)
    _need(not (fresh & old), "fresh and historical IDs overlap")
    wanted = fresh | old
    listed = [row.get("source_sha256") for row in common.iter_filings(with_markdown=False)]
    _need(
        len(listed) == len(set(listed)) and set(listed) == wanted,
        "filings.jsonl must contain exactly the listed sources",
    )
    meta = common.load_meta()
    for sha in wanted:
        info = meta.get(sha)
        _need(isinstance(info, dict), f"missing metadata: {sha}")
        if sha in fresh:
            fid = info.get("fund_id")
            _need(isinstance(fid, str) and fid.strip(), f"invalid fund_id: {sha}")
            _date(info.get("filed_on"))
        elif info.get("filed_on"):
            _date(info["filed_on"])
    rows: dict[str, list[dict]] = {}
    for row in common.read_jsonl(common.out_dir() / "splits.jsonl"):
        sha = row.get("source_sha256")
        _need(sha in wanted, f"unlisted split source: {sha!r}")
        for key in ("family_id", "template_group"):
            _need(isinstance(row.get(key), str) and row[key].strip(), f"invalid {key}: {sha}")
        rows.setdefault(sha, []).append(row)
    for sha in fresh:
        _need(len(rows.get(sha, [])) == 1, f"fresh source not exactly once in splits: {sha}")
        row = rows[sha][0]
        _need(row.get("split") == "test_oot", f"fresh source is not test_oot: {sha}")
    for key in ("family_id", "template_group"):
        shared = {rows[sha][0][key] for sha in fresh} & {row[key] for sha in old for row in rows.get(sha, [])}
        _need(not shared, f"fresh {key} shared with a historical split row")
    if assembled:
        cases = common.read_jsonl(common.dataset_dir() / "test.jsonl")
        _need(cases, "assembled test.jsonl is empty")
        ids = [case.get("id") for case in cases]
        _need(all(isinstance(case_id, str) and case_id for case_id in ids), "assembled IDs are invalid")
        _need(len(ids) == len(set(ids)), "assembled case IDs are not unique")
        sources = set()
        for case in cases:
            sha = case.get("source_sha256")
            _need(sha in fresh, f"assembled case uses unlisted source: {sha!r}")
            _need(
                case.get("fund_family_id") == rows[sha][0]["family_id"],
                f"assembled case family mismatch: {case.get('id')}",
            )
            sources.add(sha)
        _need(sources == fresh, "assembled test.jsonl is missing a selected source")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Check fresh test-item integrity.")
    parser.add_argument("--only", required=True, help="fresh source SHA256 list")
    parser.add_argument("--historical", required=True, help="frozen historical SHA256 list")
    parser.add_argument("--assembled", action="store_true", help="also check dataset/test.jsonl")
    args = parser.parse_args(argv)
    check(args.only, args.historical, args.assembled)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
