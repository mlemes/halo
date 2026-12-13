"""Verify and size the Fund Terms Review SFT splits for Halo.

The cases are whole fund documents plus their rules text, so a case runs from a few thousand to about 66k tokens and
`max_length` decides which ones train. This module measures each case with the training tokenizer's own chat template,
writes the report, and writes the rows that fit into a new directory. The audited release requires every row to fit
and preserves both input files byte for byte. Preparation never reads `test.jsonl`.

    python3 prepare_data.py --source hf --out /data/sft_prepared --max-length 16384
    python3 prepare_data.py --source /data/sft_prepared-jsonl --out /data/sft_kept --max-length 16384

Halo reads a local `dataset` entry as a `save_to_disk` tree, and a local source with no `test` split evaluates on its
`validation` split (`EVAL_SPLIT_NAMES` in `halo/data/sources/paths.py`). So after writing the kept JSONL files this
module also saves them as a DatasetDict under `<out>/hf_dataset` with those two split names, which is the directory the
SFT config points at. Each split is read through `Dataset.from_json`, one split at a time, so the conversion does not
hold both files in memory. Pass `--no-save-to-disk` to write only the JSONL files.

`datasets`, `huggingface_hub` and `transformers` are imported only when the DatasetDict, a Hub download or a real
tokenizer is needed, so the CLI runs with none of them installed when saving is skipped. A run that skips the
DatasetDict removes any `hf_dataset` left by an earlier run, so the report and the tree never describe two runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil

if __package__:
    from . import audited
else:
    import audited

# The published dataset and the revision the SFT stage reads (`fund_terms/dataset/TRAINING_DATASET.md`).
HF_DATASET = "gambitech/whitecircle-halo-finance-2026"
HF_REVISION = "4ef6fc69794dc2bbe639ec5e9a8f3f20fd713d5b"
HF_SUBDIR = "fund-terms-review/sft-2026-12-06"
HF_FILES = ("train.jsonl", "validation.jsonl", "SHA256SUMS")

# The policy and the tokenizer revision its chat template comes from; the same pair the eval pins.
MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
MODEL_REVISION = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"

SPLITS = ("train", "validation")

# Length buckets the report counts cases above, one per sequence length worth measuring on the node.
THRESHOLDS = (16384, 32768, 65536, 98304, 131072)

# 2 GB files: hashing and copying stream rather than read a whole file.
CHUNK = 8 << 20


def count_tokens(tokenizer, messages) -> int:
    """The tokens one case takes: its chat-template text, tokenized without special tokens."""
    text = tokenizer.apply_chat_template(messages, tokenize=False)
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def _sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256sums(directory, only=None, required: bool = False, pinned=None) -> list[str]:
    """Check every entry of `<directory>/SHA256SUMS` (lines of `<sha256>  <relative name>`) and return their names.

    An empty list when the directory ships no SHA256SUMS, unless `required` is set: a Hub download without it is a
    download that cannot be verified, so it raises instead of passing silently. A mismatch or a listed file that is
    missing raises a ValueError naming the file. With `pinned` each checked entry must also match its release digest.
    """
    directory = pathlib.Path(directory)
    sums = directory / "SHA256SUMS"
    if not sums.is_file():
        if required:
            raise FileNotFoundError(f"{sums} is missing: a Hub download must ship SHA256SUMS to be verified")
        return []
    verified = []
    for number, line in enumerate(sums.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 2 or len(parts[0]) != 64:
            raise ValueError(f"{sums}:{number}: expected '<sha256>  <name>', got {line!r}")
        expected, name = parts[0].lower(), parts[1].lstrip("*")
        if only is not None and name not in only:
            continue  # e.g. the sealed test split: listed, deliberately not downloaded
        if pinned is not None and expected != pinned[name]:
            raise ValueError(f"{sums}: {name} does not list the pinned audited SHA-256 {pinned[name]}")
        target = directory / name
        if not target.is_file():
            raise ValueError(f"{sums}: {name} is listed but missing from {directory}")
        actual = _sha256(target)
        if actual != expected:
            raise ValueError(f"{sums}: {name} has sha256 {actual}, the file lists {expected}")
        verified.append(name)
    if only is not None:
        absent = [name for name in only if name not in verified]
        if absent:
            raise ValueError(f"{sums} has no entry for {', '.join(absent)}; those files are unverified")
    return verified


def _read_jsonl(path: pathlib.Path) -> list[dict]:
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{number}: not JSON: {error}") from error
    return rows


def _iter_jsonl(path: pathlib.Path):
    """(1-based row number, row) one line at a time: train.jsonl is 1.8 GB and a case holds a whole document."""
    with open(path, encoding="utf-8") as handle:
        number = 0
        for line in handle:
            if not line.strip():
                continue
            number += 1
            try:
                yield number, json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{number}: not JSON: {error}") from error


def load_local(directory) -> dict[str, list[dict]]:
    """The `train` and `validation` rows of a local copy, every field kept; `test.jsonl` is never opened."""
    directory = pathlib.Path(directory)
    rows = {}
    for split in SPLITS:
        path = directory / f"{split}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing: the SFT split needs train.jsonl and validation.jsonl")
        rows[split] = _read_jsonl(path)
    return rows


def _percentile(ordered: list[int], q: float) -> float:
    """Linear interpolation over the sorted sample, as numpy's default percentile does."""
    if len(ordered) == 1:
        return float(ordered[0])
    position = q * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _stats(tokens: list[int]) -> dict:
    """count, min/max/mean, p50/p90/p99 and the strictly-above counts of THRESHOLDS; the sample stats are null when
    the group is empty."""
    ordered = sorted(tokens)
    count = len(ordered)
    return {
        "count": count,
        "min": ordered[0] if count else None,
        "max": ordered[-1] if count else None,
        "mean": (sum(ordered) / count) if count else None,
        "p50": _percentile(ordered, 0.50) if count else None,
        "p90": _percentile(ordered, 0.90) if count else None,
        "p99": _percentile(ordered, 0.99) if count else None,
        "above": {str(threshold): sum(1 for n in ordered if n > threshold) for threshold in THRESHOLDS},
    }


def length_report(rows_with_len) -> dict:
    """The length distribution overall and per `<split>/<country>` group, from [{"id","split","country","tokens"}]."""
    groups: dict[str, list[int]] = {}
    for row in rows_with_len:
        groups.setdefault(f"{row['split']}/{row['country']}", []).append(row["tokens"])
    return {
        "overall": _stats([row["tokens"] for row in rows_with_len]),
        "groups": {name: _stats(groups[name]) for name in sorted(groups)},
    }


def is_hub_source(source) -> bool:
    """The two reserved source names select Hub snapshots."""
    return str(source) in ("hf", "audited")


def resolve_source(source, revision=None) -> pathlib.Path:
    """Download the selected SFT files from the Hub or return an existing local directory.

    The literal is dispatched first, so a local directory named `hf` neither shadows the Hub selector nor turns a
    typo into a silent Hub download: a missing path raises FileNotFoundError.
    """
    if is_hub_source(source):
        is_audited = str(source) == "audited"
        if is_audited and revision not in (None, audited.DATASET_REVISION):
            raise ValueError(f"audited SFT requires dataset revision {audited.DATASET_REVISION}")
        # Imported here: the local path and `--help` need no Hub client.
        from huggingface_hub import snapshot_download  # noqa: PLC0415

        subdir = pathlib.PurePosixPath() if is_audited else pathlib.PurePosixPath(HF_SUBDIR)
        root = snapshot_download(
            repo_id=audited.DATASET_REPO if is_audited else HF_DATASET,
            repo_type="dataset",
            revision=audited.DATASET_REVISION if is_audited else revision or HF_REVISION,
            allow_patterns=[str(subdir / name) for name in HF_FILES],
        )
        return pathlib.Path(root) / subdir
    path = pathlib.Path(source)
    if not path.is_dir():
        raise FileNotFoundError(
            f"{path} is not a directory: pass one holding train.jsonl and validation.jsonl, or use 'hf' or 'audited'"
        )
    return path


SAVED_DATASET_DIR = "hf_dataset"


def _write_kept(source: pathlib.Path, destination: pathlib.Path, lengths: list[int], max_length: int,
                selected: set[int] | None = None) -> None:
    """Second pass: copy the rows whose measured length fits (and, with ``selected``, whose index is in it), in file
    order, with every field and no whitespace escaping."""
    with open(destination, "w", encoding="utf-8") as handle:
        for index, (_, row) in enumerate(_iter_jsonl(source)):
            if index >= len(lengths):
                break
            if lengths[index] <= max_length and (selected is None or index in selected):
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _case_key(case_id) -> str:
    return hashlib.sha256(str(case_id).encode("utf-8")).hexdigest()


def select_eval_subset(rows: list[dict], cases: int) -> tuple[set[int], dict[str, int]]:
    """A fixed validation subset of ``cases`` rows from ``rows`` (``{"index", "id", "country"}``, the rows that fit).

    Each country keeps its share of the rows (largest remainder, ties by country name), and within a country the rows
    with the smallest SHA-256 of their id are taken. The choice depends only on the ids and countries, not on file
    order or a random seed, so every preparation of the same rows picks the same subset. Returns the chosen indices
    and the count per country.
    """
    if cases <= 0 or cases >= len(rows):
        return {row["index"] for row in rows}, _count_by_country(rows)
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(str(row.get("country")), []).append(row)
    exact = {country: cases * len(members) / len(rows) for country, members in groups.items()}
    quota = {country: int(share) for country, share in exact.items()}
    by_remainder = sorted(groups, key=lambda country: (-(exact[country] - quota[country]), country))
    for country in by_remainder[: cases - sum(quota.values())]:
        quota[country] += 1
    chosen: set[int] = set()
    for country, members in groups.items():
        members = sorted(members, key=lambda row: (_case_key(row["id"]), row["index"]))
        chosen.update(row["index"] for row in members[: quota[country]])
    return chosen, {country: quota[country] for country in sorted(groups)}


def _count_by_country(rows: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        counts[str(row.get("country"))] = counts.get(str(row.get("country")), 0) + 1
    return dict(sorted(counts.items()))


def _save_dataset_dict(out_dir: pathlib.Path, expected_counts: dict[str, int] | None = None) -> None:
    """Save the kept JSONL files as `<out_dir>/hf_dataset`, a DatasetDict with `train` and `validation`.

    The import is lazy so the offline path and its tests need no `datasets` install; a clear error names the package
    and the flag that skips the conversion instead of failing later inside Halo's loader.
    """
    try:
        import datasets
    except ImportError as error:
        raise ImportError(
            "Saving the prepared split as a DatasetDict needs the 'datasets' package; install it "
            "(pip install datasets) or rerun with --no-save-to-disk to write only the JSONL files."
        ) from error
    # One split at a time from its file: the 1.8 GB train split never becomes a Python list here.
    splits = {split: datasets.Dataset.from_json(str(out_dir / f"{split}.jsonl")) for split in SPLITS}
    if expected_counts is not None:
        counts = {split: len(dataset) for split, dataset in splits.items()}
        if counts != expected_counts:
            raise ValueError(f"audited Arrow split counts {counts} differ from {expected_counts}")
    datasets.DatasetDict(splits).save_to_disk(str(out_dir / SAVED_DATASET_DIR))


def _preparation_id(split_sha256: dict[str, str], max_length: int, tokenizer_name: str,
                    tokenizer_revision, source_revision, eval_cases: int = 0) -> str:
    """One id over everything that decides the prepared rows: their bytes, the limit, the tokenizer, the source and
    the evaluation subset size (only when one is set, so a full-validation preparation keeps its earlier id)."""
    payload = {
        "max_length": max_length,
        "source_revision": source_revision,
        "split_sha256": dict(sorted(split_sha256.items())),
        "tokenizer": {"name": tokenizer_name, "revision": tokenizer_revision},
    }
    if eval_cases:
        payload["eval_cases"] = eval_cases
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _same_file(first: pathlib.Path, second: pathlib.Path) -> bool:
    """The same path after resolving links, or the same inode (a hard link resolves to a different path)."""
    if first.resolve() == second.resolve():
        return True
    try:
        return os.path.samefile(first, second)
    except OSError:
        return False


def _check_report_path(report_path: pathlib.Path, source_dir: pathlib.Path, out_dir: pathlib.Path) -> None:
    """Refuse a report path that aliases an input file or any output, which would truncate a 1.8 GB file."""
    resolved = report_path.resolve()
    guarded = [source_dir / name for name in (*(f"{split}.jsonl" for split in SPLITS), "test.jsonl", "SHA256SUMS")]
    guarded += [out_dir / f"{split}.jsonl" for split in SPLITS]
    for path in guarded:
        if _same_file(report_path, path):
            raise ValueError(f"{report_path} is {path}: write the report somewhere else")
    saved = (out_dir / SAVED_DATASET_DIR).resolve()
    if resolved == saved or saved in resolved.parents:
        raise ValueError(f"{report_path} is inside the saved DatasetDict {saved}: write the report somewhere else")


def _hash_tree(root: pathlib.Path) -> dict[str, str]:
    """``{relative path: sha256}`` of the files Halo reads from the saved DatasetDict (the marker file excluded)."""
    return {
        str(path.relative_to(root)): _sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "preparation_id.txt"
    }


def prepare(source, out_dir, tokenizer, max_length, report_path=None, revision=None, limit=None,
            save_to_disk: bool = False, tokenizer_revision=None, eval_cases: int = 0) -> dict:
    """Measure the cases, write the kept splits and their report, and refuse any loss from the audited release.

    Two passes over each file and one tokenization per case: the first pass stores only the length of each row (in
    order), the second re-reads the file and writes what fits. So a row of exactly `max_length` trains, nothing is
    truncated, and a split that would come out empty raises instead of training on nothing. With `save_to_disk` the
    kept splits are also saved as a DatasetDict under `<out_dir>/hf_dataset`; it is off by default so the offline path
    needs no `datasets` install, and then a stale `<out_dir>/hf_dataset` from an earlier run is removed so the report
    on disk never describes a tree that the run did not write.
    """
    is_audited = str(source) == "audited"
    tokenizer_name = str(getattr(tokenizer, "name_or_path", "fake"))
    if is_audited:
        audited.validate_settings(max_length, limit, eval_cases)
        if (tokenizer_name, tokenizer_revision) != (MODEL, MODEL_REVISION):
            raise ValueError(f"audited SFT requires tokenizer {MODEL} at {MODEL_REVISION}")
    directory = resolve_source(source, revision)
    from_hub = is_hub_source(source)
    split_names = ("train.jsonl", "validation.jsonl")
    pinned = {f"{split}.jsonl": digest for split, digest in audited.SPLIT_SHA256.items()} if is_audited else None
    verified = verify_sha256sums(directory, only=split_names, required=from_hub, pinned=pinned)
    if from_hub and sorted(verified) != sorted(split_names):
        raise ValueError(f"{directory}/SHA256SUMS verified {verified}, not both SFT splits")
    out_dir = pathlib.Path(out_dir)
    saved_dir = out_dir / SAVED_DATASET_DIR
    report_path = pathlib.Path(report_path) if report_path else out_dir / "length_report.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Every destination is opened for writing (truncating it), so none may be any protected source, not just the one
    # of its own name (a hard link to the other split is a different path and the same inode), nor another destination.
    # Resolved paths are compared whether or not the files exist: a dangling symlink still writes to its target.
    destinations = [out_dir / f"{split}.jsonl" for split in SPLITS]
    protected = [directory / name for name in (*(f"{split}.jsonl" for split in SPLITS), "test.jsonl", "SHA256SUMS")]
    for destination in destinations:
        if any(_same_file(destination, source) for source in protected):
            raise ValueError(f"{destination} is a source file: write the kept rows to another directory")
    for index, first in enumerate(destinations):
        for second in destinations[index + 1:]:
            if _same_file(first, second):
                raise ValueError(f"{first} and {second} are the same file: remove one before preparing")
    # The saved tree is replaced (or removed) below, so a source that lives inside it would be deleted with it.
    saved_resolved = saved_dir.resolve()
    if directory.resolve() == saved_resolved or saved_resolved in directory.resolve().parents:
        raise ValueError(f"the source {directory} is inside {saved_dir}, which this run replaces: move the source "
                         "or write to another --out")
    _check_report_path(report_path, directory, out_dir)

    if eval_cases < 0:
        raise ValueError(f"eval_cases must be 0 (every validation row) or positive, got {eval_cases}")
    measured: list[dict] = []
    longest_kept = 0
    kept: dict[str, int] = {}
    dropped: dict[str, list[dict]] = {}
    eval_subset = None
    for split in SPLITS:
        path = directory / f"{split}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing: the SFT split needs train.jsonl and validation.jsonl")
        lengths: list[int] = []
        drops: list[dict] = []
        fitting: list[dict] = []
        for index, (_, row) in enumerate(_iter_jsonl(path)):
            if limit is not None and len(lengths) >= limit:
                break
            tokens = count_tokens(tokenizer, row["messages"])
            lengths.append(tokens)
            measured.append(
                {"id": row.get("id"), "split": split, "country": row.get("country"), "tokens": tokens}
            )
            if tokens > max_length:
                if is_audited:
                    raise ValueError(f"{path}: row {index + 1} has {tokens} tokens, above audited max_length={max_length}")
                drops.append({"id": row.get("id"), "country": row.get("country"), "tokens": tokens})
            else:
                fitting.append({"index": index, "id": row.get("id"), "country": row.get("country"), "tokens": tokens})
        selected = None
        if split == "validation" and eval_cases:
            selected, per_country = select_eval_subset(fitting, eval_cases)
            eval_subset = {
                "requested": eval_cases,
                "cases": len(selected),
                "of_fitting": len(fitting),
                "by_country": per_country,
                "rule": "per-country share of the fitting rows (largest remainder); within a country the smallest "
                        "sha256(id)",
                "ids": sorted(str(row["id"]) for row in fitting if row["index"] in selected),
            }
        written = [row for row in fitting if selected is None or row["index"] in selected]
        longest_kept = max([longest_kept, *(row["tokens"] for row in written)])
        kept[split] = len(written)
        dropped[split] = drops
        if is_audited:
            expected = audited.SPLIT_COUNTS[split]
            if kept[split] != expected:
                raise ValueError(f"{path}: audited {split} split has {kept[split]} rows, expected {expected}")
            continue
        if kept[split] == 0:
            raise ValueError(
                f"{path}: none of its {len(lengths)} measured {split} rows is at most max_length={max_length}; "
                f"raise max_length and measure again"
            )
        _write_kept(path, out_dir / f"{split}.jsonl", lengths, max_length, selected)

    if is_audited:
        for destination in destinations:
            shutil.copyfile(directory / destination.name, destination)
    split_sha256 = {split: _sha256(out_dir / f"{split}.jsonl") for split in SPLITS}
    if is_audited and split_sha256 != audited.SPLIT_SHA256:
        raise ValueError("the copied JSONL files differ from the pinned audited SHA-256 digests")
    source_revision = (audited.DATASET_REVISION if is_audited else revision or HF_REVISION) if from_hub else None
    preparation_id = _preparation_id(split_sha256, max_length, tokenizer_name, tokenizer_revision, source_revision,
                                     eval_cases)

    arrow_sha256 = None
    if save_to_disk:
        if is_audited:
            if saved_dir.is_dir():
                shutil.rmtree(saved_dir)
            _save_dataset_dict(out_dir, expected_counts=audited.SPLIT_COUNTS)
        else:
            _save_dataset_dict(out_dir)
        saved_dir.mkdir(parents=True, exist_ok=True)
        (saved_dir / "preparation_id.txt").write_text(preparation_id + "\n", encoding="utf-8")
        arrow_sha256 = _hash_tree(saved_dir)
    elif saved_dir.is_dir():
        shutil.rmtree(saved_dir)
    elif saved_dir.exists():
        saved_dir.unlink()

    report = {
        "max_length": max_length,
        "kept": kept,
        "dropped": dropped,
        # Every kept row goes to Halo; this is the width the trial must hold even when longer rows were dropped.
        "longest_kept": longest_kept,
        "report": length_report(measured),
        "tokenizer": tokenizer_name,
        "preparation_id": preparation_id,
        "split_sha256": split_sha256,
        "hf_dataset": bool(save_to_disk),
        # The files Halo actually reads; the JSONL hashes above cover only what they were written from.
        "hf_dataset_sha256": arrow_sha256 if save_to_disk else None,
        "source_revision": source_revision or "local",
    }
    if eval_subset is not None:
        # `kept["validation"]` counts the subset; the rows that fit but were left out are not in `dropped`.
        report["eval_subset"] = eval_subset
    if limit is not None:
        report["limit"] = limit
    if is_audited:
        report.update(source_repo=audited.DATASET_REPO, tokenizer_revision=tokenizer_revision)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def load_tokenizer(name=MODEL, revision=MODEL_REVISION):
    """The policy's own tokenizer. AutoTokenizer fetches the tokenizer files only, never the 30B weights."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name, revision=revision, trust_remote_code=False)


def _shown(value) -> str:
    return "-" if value is None else f"{value:.0f}"


def _print_summary(report: dict, out_dir) -> None:
    header = f"max_length {report['max_length']}  tokenizer {report['tokenizer']}"
    if "limit" in report:
        header += f"  limit {report['limit']}"
    print(header)
    for split in SPLITS:
        for name, stats in report["report"]["groups"].items():
            if name.split("/", 1)[0] != split:
                continue
            print(
                f"  {name}: n={stats['count']} max={_shown(stats['max'])} "
                f"p50={_shown(stats['p50'])} p99={_shown(stats['p99'])}"
            )
        print(f"  {split}: kept {report['kept'][split]}, dropped {len(report['dropped'][split])}")
    if "eval_subset" in report:
        subset = report["eval_subset"]
        print(f"  validation subset: {subset['cases']} of {subset['of_fitting']} fitting rows {subset['by_country']}")
    print(f"wrote {out_dir} and the length report")


def main(argv=None, tokenizer=None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure the Fund Terms Review SFT cases and keep the ones that fit max_length."
    )
    parser.add_argument(
        "--source",
        required=True,
        help="A local directory, 'hf' for the legacy Hub dataset, or 'audited' for the audited release.",
    )
    parser.add_argument("--out", required=True, help="Directory the kept train.jsonl and validation.jsonl go to.")
    parser.add_argument(
        "--max-length",
        required=True,
        type=int,
        help="Drop a case whose rendered token count is above this; a case of exactly this length is kept.",
    )
    parser.add_argument("--tokenizer", default=MODEL, help=f"Tokenizer to measure with (default {MODEL}).")
    parser.add_argument("--tokenizer-revision", default=MODEL_REVISION, help="Hub revision of that tokenizer.")
    parser.add_argument("--report", default=None, help="JSON report path (default <out>/length_report.json).")
    parser.add_argument("--hf-revision", help="Dataset revision. Each Hub source defaults to its pinned revision.")
    parser.add_argument("--limit", type=int, default=None, help="Measure only the first N rows of each split.")
    parser.add_argument(
        "--eval-cases",
        type=int,
        default=0,
        help="Keep a fixed subset of this many validation rows (per-country shares, smallest sha256(id) first); "
        "0 keeps every validation row that fits.",
    )
    parser.add_argument(
        "--no-save-to-disk",
        action="store_true",
        help="Write only the kept JSONL files, not the DatasetDict under <out>/hf_dataset.",
    )
    args = parser.parse_args(argv)
    if args.source == "audited":
        try:
            audited.validate_settings(args.max_length, args.limit, args.eval_cases)
        except ValueError as error:
            parser.error(str(error))
        if args.hf_revision not in (None, audited.DATASET_REVISION):
            parser.error(f"audited SFT requires dataset revision {audited.DATASET_REVISION}")
        if (args.tokenizer, args.tokenizer_revision) != (MODEL, MODEL_REVISION):
            parser.error(f"audited SFT requires tokenizer {MODEL} at {MODEL_REVISION}")
    if tokenizer is None:
        tokenizer = load_tokenizer(args.tokenizer, args.tokenizer_revision)
    report = prepare(
        args.source,
        args.out,
        tokenizer,
        args.max_length,
        report_path=args.report,
        revision=args.hf_revision,
        limit=args.limit,
        save_to_disk=not args.no_save_to_disk,
        tokenizer_revision=args.tokenizer_revision,
        eval_cases=args.eval_cases,
    )
    _print_summary(report, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
