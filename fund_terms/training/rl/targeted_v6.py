# SPDX-License-Identifier: Apache-2.0
"""Select the targeted V6 train cases and collect four more answers per prompt."""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from collections.abc import Iterable
from copy import deepcopy
from pathlib import Path

import httpx

for directory in (Path(__file__).resolve().parents[3], Path(__file__).resolve().parent):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import audited_rl  # noqa: E402
import visible_ids  # noqa: E402
from build_groups import halo_measurer  # noqa: E402
from collect_rollouts import THINKING_KWARGS  # noqa: E402

from fund_terms.results import signal_v6, visible_v6  # noqa: E402

EXTRA_SEEDS = (46, 47, 48, 49)
ALL_SEEDS = audited_rl.SEEDS + EXTRA_SEEDS
CELLS = tuple(
    sorted((country, verdict) for country in ("BR", "US") for verdict in set(audited_rl.STRATUM_VERDICT.values()))
)


def _selection_hash(case: dict) -> bytes:
    return hashlib.sha256(f"v6-targeted-1:{case['id']}".encode()).digest()


def select(cases: Iterable[dict], promising_ids: Iterable[str]) -> list[dict]:
    """Return the original cases in two balanced blocks of 48 from the 192 train cases."""
    try:
        cases = list(cases)
        ids = list(promising_ids)
    except TypeError as error:
        raise ValueError("expected iterables of cases and promising IDs") from error
    if len(cases) != 192:
        raise ValueError("expected 192 train cases")
    if len(ids) != 22 or any(not isinstance(case_id, str) for case_id in ids) or len(set(ids)) != 22:
        raise ValueError("expected 22 distinct promising IDs")

    cells = {cell: [] for cell in CELLS}
    by_id = {}
    for case in cases:
        if not isinstance(case, dict) or case.get("split") != "train":
            raise ValueError("expected a train split case")
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id.strip() or case_id in by_id:
            raise ValueError("train case IDs must be nonempty and distinct")
        try:
            content = case["messages"][1]["content"]
            verdict = json.loads(content, object_pairs_hook=audited_rl._unique_object)["overall"]
        except (IndexError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{case_id}: invalid reference verdict") from error
        country = case.get("country")
        if not isinstance(country, str) or not isinstance(verdict, str):
            raise ValueError(f"{case_id}: invalid country or verdict")
        cell = (country, verdict)
        if cell not in CELLS:
            raise ValueError(f"{case_id}: invalid country or verdict")
        cells[cell].append(case)
        by_id[case_id] = cell

    if any(len(cell) != 32 for cell in cells.values()):
        raise ValueError("expected 32 train cases per country and verdict")
    promising = set(ids)
    if promising - by_id.keys() or any(by_id[case_id][1] == "approvable" for case_id in promising):
        raise ValueError("promising IDs must belong to non-approval train cases")
    if Counter(by_id[case_id][0] for case_id in promising) != {"BR": 11, "US": 11}:
        raise ValueError("expected 11 promising cases per country")

    selected_cells = []
    for cell in cells.values():
        retained = [case for case in cell if case["id"] in promising]
        remaining = sorted((case for case in cell if case["id"] not in promising), key=_selection_hash)
        selected_cells.append(sorted(retained + remaining[: 16 - len(retained)], key=_selection_hash))
    return [case for group in zip(*selected_cells, strict=True) for case in group]


def combine(first: dict, extra: dict) -> dict:
    """Validate two four-answer batches and return one new eight-answer rollout."""
    if not isinstance(first, dict) or not isinstance(extra, dict):
        raise ValueError("expected two rollout objects")
    case_id = first.get("case_id")
    prompt = first.get("prompt")
    if not isinstance(case_id, str) or not case_id.strip():
        raise ValueError("expected a rollout case ID")
    if (
        not isinstance(prompt, list)
        or len(prompt) != 1
        or not isinstance(prompt[0], dict)
        or prompt[0].keys() != {"role", "content"}
        or prompt[0]["role"] != "user"
        or not isinstance(prompt[0]["content"], str)
        or not prompt[0]["content"].strip()
    ):
        raise ValueError(f"{case_id}: expected one user prompt")

    expected = {"case_id": case_id, "prompt": prompt}
    for row, seeds in ((first, audited_rl.SEEDS), (extra, EXTRA_SEEDS)):
        audited_rl._validate_rollout(row, expected, visible_ids.MODEL, signal_v6.REVISION, seeds=seeds)
        if row.get("chat_template_kwargs", THINKING_KWARGS) != THINKING_KWARGS:
            raise ValueError(f"{case_id}: rollout chat template settings differ")

    for field in ("prompt_tokens", "completion_tokens"):
        if (field in first) != (field in extra):
            raise ValueError(f"{case_id}: measured {field} must be present in both batches or neither")
    if "prompt_tokens" in first and first["prompt_tokens"] != extra["prompt_tokens"]:
        raise ValueError(f"{case_id}: measured prompt token counts differ")

    result = {**first, "seeds": list(ALL_SEEDS)}
    for field in ("completions", "finish_reasons"):
        result[field] = first[field] + extra[field]
    if "completion_tokens" in first:
        result["completion_tokens"] = first["completion_tokens"] + extra["completion_tokens"]
    if "usage" in first or "usage" in extra:
        result["usage"] = first.get("usage", [None] * len(audited_rl.SEEDS)) + extra.get(
            "usage", [None] * len(EXTRA_SEEDS)
        )
    return deepcopy(result)


def _read_batch(
    path: Path, prompts: list[dict], seeds: tuple[int, ...], *, pinned_digest: str | None = None
) -> list[dict]:
    rows, digest = audited_rl._parse_jsonl(path)
    recorded, _ = audited_rl._parse_jsonl(Path(f"{path}.manifest.json"))
    expected = audited_rl._manifest(prompts, visible_ids.MODEL, signal_v6.REVISION, signal_v6.EXPORT, seeds=seeds)
    expected["rollouts_sha256"] = digest
    if (
        (pinned_digest is not None and digest != pinned_digest)
        or len(recorded) != 1
        or audited_rl._canonical(recorded[0]) != audited_rl._canonical(expected)
        or len(rows) != len(prompts)
    ):
        raise ValueError(f"{path}: rollout bytes, manifest or row count differs from the expected batch")
    for row, prompt in zip(rows, prompts, strict=True):
        audited_rl._validate_rollout(row, prompt, visible_ids.MODEL, signal_v6.REVISION, seeds=seeds)
    return rows


def load_selected(train: Path, prior: Path) -> tuple[list[dict], list[dict], set[str]]:
    """Return selected train cases, their frozen visible rollouts, and all promising IDs."""
    prompts = visible_ids.prompts(train)
    prior_rows = _read_batch(prior, prompts, audited_rl.SEEDS, pinned_digest=visible_v6.ROLLOUTS)
    pool = audited_rl.load_pool(train, audited_rl.DEFAULT_POOL, 8)
    cases = pool[4 * audited_rl.BLOCK_SIZE :]
    promising_ids = set()
    for case, row in zip(cases, prior_rows, strict=True):
        if case["id"] != row["case_id"]:
            raise ValueError("prior rollout case order differs from the audited pool")
        original, reference = case["messages"]
        gold = json.loads(reference["content"], object_pairs_hook=audited_rl._unique_object)
        summary = visible_v6.summarize(original["content"], case["country"], gold, row["completions"])
        if summary["distinct_upper"]:
            promising_ids.add(case["id"])

    selected = select(cases, promising_ids)
    by_id = {row["case_id"]: row for row in prior_rows}
    return selected, [by_id[case["id"]] for case in selected], promising_ids


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    export = stages.add_parser("export", help="write the selected visible prompts")
    collect = stages.add_parser("collect", help="sample four extra answers and join the two batches")
    for stage in (export, collect):
        stage.add_argument("--train", type=Path, required=True)
        stage.add_argument("--prior", type=Path, required=True)
        stage.add_argument("--out", type=Path, required=True)
    collect.add_argument("--prompts", type=Path, required=True)
    collect.add_argument("--model-dir", type=Path, required=True)
    collect.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    collect.add_argument("--timeout", type=float, default=600.0)
    collect.add_argument("--concurrency", type=int, default=32)
    args = parser.parse_args(argv)

    try:
        _, prior_rows, _ = load_selected(args.train, args.prior)
        prompts = [{"case_id": row["case_id"], "prompt": row["prompt"]} for row in prior_rows]
        if args.stage == "export":
            digest = audited_rl._write_jsonl(args.out, prompts)
            print(json.dumps({"rows": len(prompts), "prompts_sha256": digest}))  # noqa: T201
            return 0

        recorded, _ = audited_rl._parse_jsonl(args.prompts)
        if recorded != prompts:
            raise ValueError("--prompts differs from the selected visible prompts")
        if not re.fullmatch(r"http://(?:127\.0\.0\.1|localhost|\[::1\])(?::[0-9]{1,5})?/v1/?", args.base_url):
            raise ValueError("--base-url must be a loopback address")
        audited_rl._validate_concurrency(args.concurrency)
        manifest_path = Path(f"{args.out}.manifest.json")
        if args.out.exists() or manifest_path.exists():
            raise FileExistsError(f"{args.out}: choose a fresh rollout output path")
        audited_rl._checkpoint(visible_ids.MODEL, signal_v6.REVISION, args.model_dir, signal_v6.EXPORT)

        extra_path = args.out.with_name(f"{args.out.stem}.extra{args.out.suffix}")
        if not extra_path.exists():
            measurer = halo_measurer(str(args.model_dir))
            with httpx.Client(base_url=args.base_url, timeout=args.timeout, trust_env=False) as client:
                audited_rl.collect(
                    client,
                    prompts,
                    extra_path,
                    model=visible_ids.MODEL,
                    revision=signal_v6.REVISION,
                    export_sha256=signal_v6.EXPORT,
                    measurer=measurer,
                    concurrency=args.concurrency,
                    seeds=EXTRA_SEEDS,
                )

        extra_rows = _read_batch(extra_path, prompts, EXTRA_SEEDS)
        rows = [combine(first, extra) for first, extra in zip(prior_rows, extra_rows, strict=True)]
        manifest = audited_rl._manifest(
            prompts, visible_ids.MODEL, signal_v6.REVISION, signal_v6.EXPORT, seeds=ALL_SEEDS
        )
        manifest["rollouts_sha256"] = audited_rl._write_jsonl(args.out, rows)
        audited_rl._write_jsonl(manifest_path, [manifest])
        print(json.dumps({"rows": len(rows), "rollouts": str(args.out)}))  # noqa: T201
        return 0
    except (OSError, ValueError, RuntimeError, KeyError, httpx.HTTPError) as error:
        print(f"targeted_v6.py {args.stage}: {error}", file=sys.stderr)  # noqa: T201
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
