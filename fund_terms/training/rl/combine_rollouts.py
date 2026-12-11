# SPDX-License-Identifier: Apache-2.0
"""Join per-shard rollout files into the one file `build_groups.py merge` reads, with its collector manifest.

A collection run is split over many jobs, and each job collects from its own case file: its shard manifest attests the
shard's rows, case IDs, prompt hashes and the served export as that job saw it. This puts the shards back together:
the rows are concatenated in shard order, byte for byte, and one manifest records what a production merge checks
(the shared sampling settings, the train case file's digest, every case's prompt hash, the joined rows' content
digest and the export digest). Every refusal happens before either file is written, and the two files are staged
beside the output and renamed, so a failed combine leaves no output behind.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import _paths  # noqa: F401
from build_groups import file_sha256
from collect_rollouts import _sha256 as prompt_hash
from collect_rollouts import export_digest, read_jsonl
from task_score import case_prompt

# What every shard of one collection run must agree on: the served checkpoint, its export and the sampling settings.
SHARED_KEYS = (
    "revision",
    "model",
    "seed",
    "group_size",
    "temperature",
    "top_p",
    "max_tokens",
    "chat_template_kwargs",
    "export_digest",
)


class CombineRefused(ValueError):
    """The shards cannot be joined into one rollout file that a production merge would accept."""


def case_ids_digest(case_ids) -> str:
    """The collector's digest of an ordered ID list: the bytes of its file, one ID per line."""
    return hashlib.sha256("".join(f"{case_id}\n" for case_id in case_ids).encode("utf-8")).hexdigest()


def _rollouts_digest_bytes(data: bytes) -> str:
    """The collector's semantic digest calculated from already-read shard bytes."""
    rows = sorted(
        json.dumps(
            {"case_id": row.get("case_id"), "prompt": row.get("prompt"), "completions": row.get("completions")},
            sort_keys=True, ensure_ascii=False,
        )
        for row in (json.loads(line) for line in data.splitlines() if line.strip())
    )
    digest = hashlib.sha256()
    for row in rows:
        digest.update(hashlib.sha256(row.encode("utf-8")).digest())
    return digest.hexdigest()


def _manifest_beside(shard: Path) -> tuple[dict, Path, bytes]:
    """The shard's collector manifest and its path, after checking it describes the shard's rows as they are now."""
    manifest_path = Path(f"{shard}.manifest.json")
    if not shard.is_file():
        raise CombineRefused(f"shard {shard} does not exist")
    if not manifest_path.is_file():
        raise CombineRefused(
            f"{shard} has no {manifest_path.name}: every shard needs the collector's manifest beside it"
        )
    try:
        data = shard.read_bytes()
    except OSError as error:
        raise CombineRefused(f"cannot read shard {shard}: {error.strerror}") from error
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise CombineRefused(f"{manifest_path} is not a JSON manifest: {error}") from error
    if not isinstance(manifest, dict):
        raise CombineRefused(f"{manifest_path} does not hold a manifest object")
    if "tool_schema_sha256" in manifest:
        raise CombineRefused(
            f"{manifest_path} records a tool_schema_sha256: the shard was collected with the lookup tool turn, "
            "so it is not the single-turn rollout file a merge prices"
        )
    recorded = manifest.get("rollouts_sha256")
    if not recorded:
        raise CombineRefused(f"{manifest_path} records no rollouts_sha256, so nothing binds it to the shard's rows")
    actual = _rollouts_digest_bytes(data)
    if actual != recorded:
        raise CombineRefused(
            f"{shard} hashes to {actual}, not its manifest's rollouts_sha256 {recorded}: edited after collection"
        )
    return manifest, manifest_path, data


def _shared(manifests: list[tuple[Path, dict]]) -> dict:
    """The settings every shard agrees on, or a refusal naming what differs."""
    first_path, first = manifests[0]
    missing = [key for key in SHARED_KEYS if key not in first]
    if missing:
        raise CombineRefused(f"{first_path}.manifest.json records no {', '.join(missing)}")
    for path, manifest in manifests[1:]:
        differing = [key for key in SHARED_KEYS if manifest.get(key) != first.get(key)]
        if differing:
            raise CombineRefused(
                f"{path}.manifest.json differs from {first_path}.manifest.json in {', '.join(differing)}: "
                "the shards are not one collection run"
            )
    return {key: first[key] for key in SHARED_KEYS}


def _case_index(cases_path: Path) -> tuple[dict, set, dict]:
    """The cases of --cases by ID, the IDs the file names more than once, and each case's line without its
    trailing newline, so a shard case file can be held to the same bytes."""
    try:
        data = cases_path.read_bytes()
    except OSError as error:
        raise CombineRefused(f"cannot read --cases {cases_path}: {error.strerror}") from error
    by_id: dict[str, dict] = {}
    lines: dict[str, bytes] = {}
    repeated: set = set()
    for line in data.split(b"\n"):
        if not line.strip():
            continue
        try:
            case = json.loads(line)
        except ValueError as error:
            raise CombineRefused(f"--cases {cases_path} holds a line that is not JSON: {error}") from error
        case_id = case.get("id") if isinstance(case, dict) else None
        if case_id in by_id:
            repeated.add(case_id)
        else:
            by_id[case_id] = case
            lines[case_id] = line
    return by_id, repeated, lines


def _shard_case_lines(shard_cases: Path, manifest: dict, manifest_path: Path, cases_path: Path, cases: dict,
                      line_of: dict) -> None:
    """Check one shard's case file against its manifest and the --cases lines, returning the manifest's case IDs.

    The collector records the digest of the case file it read, so a re-run that changes the file is refused. Every
    line must be byte-identical to the --cases line with the same ID: the shard priced exactly the cases the merge
    prices. Every case the manifest lists must be in the file, with or without rows behind it."""
    case_ids = manifest.get("case_ids")
    if not isinstance(case_ids, list) or not case_ids:
        raise CombineRefused(f"{manifest_path} records no case_ids, so the shard's cases are unknown")
    recorded = manifest.get("cases_sha256")
    if not recorded:
        raise CombineRefused(f"{manifest_path} records no cases_sha256, so nothing binds it to {shard_cases}")
    actual = file_sha256(shard_cases)
    if actual != recorded:
        raise CombineRefused(
            f"{shard_cases} hashes to {actual}, not its shard manifest's cases_sha256 {recorded}: "
            "edited after collection"
        )
    listed = []
    for line in shard_cases.read_bytes().split(b"\n"):
        if not line.strip():
            continue
        try:
            case_id = json.loads(line).get("id")
        except (ValueError, AttributeError) as error:
            raise CombineRefused(f"{shard_cases} holds a line that is not a case: {error}") from error
        if case_id not in cases:
            raise CombineRefused(f"{shard_cases} holds case ID {case_id!r}, which --cases {cases_path} does not")
        if line != line_of[case_id]:
            raise CombineRefused(
                f"{shard_cases}: case ID {case_id!r} is not the same line as in --cases {cases_path}"
            )
        listed.append(case_id)
    if len(listed) != len(set(listed)):
        raise CombineRefused(f"{shard_cases} names a case ID more than once")
    missing = [case_id for case_id in manifest["case_ids"] if case_id not in set(listed)]
    if missing:
        raise CombineRefused(f"{shard_cases} holds no case {missing} its manifest's case_ids list")


def _logged_failures(shard: Path) -> set:
    """Case IDs the collector logged as failed for ``shard`` (``<shard>.errors.jsonl``), empty when there is no log."""
    log = Path(f"{shard}.errors.jsonl")
    if not log.exists():
        return set()
    return {row.get("case_id") for row in read_jsonl(log)}


def _rows_and_ids(shard: Path, manifest: dict, manifest_path: Path, data: bytes) -> tuple[list[dict], list, list]:
    """The shard's parsed rows, the case IDs its manifest lists and the ones that failed.

    The collector lists every requested case in the manifest and writes a case it could not collect to
    ``<shard>.errors.jsonl`` instead of the rows. A resume appends a retried case after the earlier rows, so the rows
    need not keep the manifest's order: each row must name a listed case, no case may repeat, and every listed case
    without a row must be in that log."""
    case_ids = manifest.get("case_ids")
    if not isinstance(case_ids, list) or not case_ids:
        raise CombineRefused(f"{manifest_path} records no case_ids, so the shard's cases are unknown")
    try:
        rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    except ValueError as error:
        raise CombineRefused(f"{shard} holds a line that is not JSON: {error}") from error
    row_ids = [row.get("case_id") for row in rows]
    known = set(case_ids)
    unknown = [case_id for case_id in row_ids if case_id not in known]
    if unknown:
        raise CombineRefused(f"{shard}: its rows name the cases {unknown}, not its manifest's case_ids {case_ids}")
    repeated = sorted({case_id for case_id in row_ids if row_ids.count(case_id) > 1})
    if repeated:
        raise CombineRefused(f"{shard}: its rows name the cases {repeated} more than once")
    failed = [case_id for case_id in case_ids if case_id not in set(row_ids)]
    unlogged = [case_id for case_id in failed if case_id not in _logged_failures(shard)]
    if unlogged:
        raise CombineRefused(f"{shard}: cases {unlogged} have no row and are not in {shard.name}.errors.jsonl")
    return rows, case_ids, failed


def _served_export(recorded, export_dir) -> tuple[str | None, bool]:
    """The export digest to record and whether this combine attested it, from the shards' value and --export-dir."""
    if export_dir is None:
        return recorded, False
    directory = Path(export_dir)
    if not directory.is_dir():
        raise CombineRefused(f"--export-dir {directory} is not a directory")
    try:
        served = export_digest(directory)
    except OSError as error:
        raise CombineRefused(f"--export-dir {directory} cannot be hashed: {error}") from error
    if recorded and served != recorded:
        raise CombineRefused(f"the export's digest {served} is not the shards' recorded {recorded}")
    if recorded:
        return recorded, False
    return served, True


def combine(shards: list[Path], cases: Path, out: Path, export_dir: Path | None = None,
            shard_cases: list[Path] | None = None) -> dict:
    """Join ``shards`` into ``out`` and write the merge-shaped ``out.manifest.json``; return the manifest.

    Every check runs before anything is written: a refusal raises :class:`CombineRefused` and leaves neither file
    behind. The rows are copied in shard order, and the manifest records the shards it was built from. When
    ``shard_cases`` is given (one case file per shard, in the same order), each shard's case file is checked against
    its manifest's digest, its rows and the ``--cases`` lines, and the manifest records that it was.
    """
    shard_paths = [Path(shard) for shard in shards]
    if not shard_paths:
        raise CombineRefused("no shards: pass at least one collected rollouts file")
    cases_path, out_path = Path(cases), Path(out)
    manifest_path = Path(f"{out_path}.manifest.json")
    shard_case_paths = [Path(path) for path in shard_cases] if shard_cases is not None else None
    if shard_case_paths is not None and len(shard_case_paths) != len(shard_paths):
        raise CombineRefused(
            f"--shard-cases names {len(shard_case_paths)} case files for {len(shard_paths)} shards: pass one per shard, "
            "in the same order"
        )
    by_id, repeated, line_of = _case_index(cases_path)
    found = [(shard, *_manifest_beside(shard)) for shard in shard_paths]
    shared = _shared([(shard, manifest) for shard, manifest, _, _data in found])
    if shard_case_paths is not None:
        for (shard, manifest, shard_manifest_path, _data), case_file in zip(found, shard_case_paths, strict=True):
            if not case_file.is_file():
                raise CombineRefused(f"--shard-cases {case_file} of {shard} does not exist")
            _shard_case_lines(case_file, manifest, shard_manifest_path, cases_path, by_id, line_of)

    seen: dict[str, Path] = {}
    case_ids: list[str] = []
    prompt_sha256: dict[str, str] = {}
    combined_from = []
    failed_case_ids: list[str] = []
    rows_total = 0
    for shard, manifest, shard_manifest_path, data in found:
        rows, shard_case_ids, shard_failed = _rows_and_ids(shard, manifest, shard_manifest_path, data)
        failed_case_ids += shard_failed
        rows_total += len(rows)
        recorded_prompts = manifest.get("prompt_sha256") or {}
        for case_id in shard_case_ids:
            if case_id in seen:
                raise CombineRefused(
                    f"case id {case_id!r} appears twice in {shard}"
                    if seen[case_id] == shard
                    else f"case id {case_id!r} appears in two shards: {seen[case_id]} and {shard}"
                )
            case = by_id.get(case_id)
            if case is None:
                raise CombineRefused(f"case id {case_id!r} of {shard} is not in --cases {cases_path}")
            if case_id in repeated:
                raise CombineRefused(f"ambiguous case ID {case_id!r}: --cases {cases_path} holds it more than once")
            if case.get("split") != "train":
                raise CombineRefused(f"case ID {case_id!r} does not belong to the train split")
            try:
                digest = prompt_hash(case_prompt(case))
            except (KeyError, TypeError) as error:
                raise CombineRefused(f"case ID {case_id!r} has no prompt: {error}") from error
            if recorded_prompts.get(case_id) != digest:
                raise CombineRefused(
                    f"case ID {case_id!r}: its prompt hashes to {digest}, not the {recorded_prompts.get(case_id)} "
                    f"{shard_manifest_path.name} recorded"
                )
            seen[case_id] = shard
            case_ids.append(case_id)
            prompt_sha256[case_id] = digest
        combined_from.append({"path": shard.name, "rollouts_sha256": manifest["rollouts_sha256"]})

    export, attested = _served_export(shared["export_digest"], export_dir)
    rows_bytes = b"".join(data for _, _, _, data in found)
    manifest = {
        "case_ids": case_ids,
        "prompt_sha256": prompt_sha256,
        "n_cases": len(case_ids),
        "case_ids_sha256": case_ids_digest(case_ids),
        "cases_sha256": file_sha256(cases_path),
        "rollouts_rows": rows_total,
        "failed_case_ids": failed_case_ids,
        "shard_cases_verified": shard_case_paths is not None,
        "combined_from": combined_from,
        **shared,
        "export_digest": export,
    }
    if attested:
        manifest["export_digest_attested"] = True

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    rows_tmp = out_path.with_name(f".{out_path.name}.tmp-{pid}")
    manifest_tmp = manifest_path.with_name(f".{manifest_path.name}.tmp-{pid}")
    try:
        rows_tmp.write_bytes(rows_bytes)
        manifest["rollouts_sha256"] = _rollouts_digest_bytes(rows_bytes)
        manifest_tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(rows_tmp, out_path)
        os.replace(manifest_tmp, manifest_path)
    except BaseException:
        rows_tmp.unlink(missing_ok=True)
        manifest_tmp.unlink(missing_ok=True)
        raise
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", nargs="+", type=Path, required=True, help="collected rollouts files, in order")
    parser.add_argument(
        "--shard-cases",
        nargs="+",
        type=Path,
        help="each shard's case file, one per --shards entry in the same order; each is checked against its shard",
    )
    parser.add_argument("--cases", required=True, help="the train case file the merged rollouts are priced against")
    parser.add_argument("--out", required=True, help="merged rollouts JSONL; the manifest goes to <out>.manifest.json")
    parser.add_argument(
        "--export-dir",
        type=Path,
        help="the served export; its digest is recorded (and attested here) when no shard records one",
    )
    args = parser.parse_args(argv)
    try:
        manifest = combine(args.shards, Path(args.cases), Path(args.out), args.export_dir, args.shard_cases)
    except (ValueError, OSError) as error:  # CombineRefused included; a refusal writes nothing
        print(f"combine_rollouts.py: {error}", file=sys.stderr)
        return 2
    print(json.dumps(manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
