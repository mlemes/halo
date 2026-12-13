# SPDX-License-Identifier: Apache-2.0
"""Export, collect and merge the frozen audited RL dataset."""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import sys
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

TRAIN_SHA256 = "e35e0faa128a6b9cdba59f408f92a9aeb91ce8bb9b0fe34df05876a6fe8d1bba"
POOL_SHA256 = "0e080d8ba47522d2f2bb095da240175f3a7493f66469c060ad57684bc601852a"
DEFAULT_POOL = Path(__file__).resolve().parent / "config/audited-pool.csv"
BLOCK_SIZE = 48
MAX_BLOCKS = 8
SEEDS = (42, 43, 44, 45)
TEMPERATURE = 0.7
TOP_P = 0.95
MAX_PROMPT_TOKENS = 92_160
MAX_COMPLETION_TOKENS = 6_144
MAX_CONCURRENCY = 32
GENERATION_LIMIT = MAX_COMPLETION_TOKENS - 16  # reserve template and EOS tokens
POLICIES = ("vague", "irrelevant", "unsupported")
STRATUM_VERDICT = {
    "a": "approvable",
    "m": "insufficient_information",
    **dict.fromkeys(("r", "i", "ri", "rm", "im", "rim"), "not_approvable"),
}


def _canonical(row: dict) -> bytes:
    return json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def rollout_digest(row: dict) -> str:
    """Digest of the entire rollout object used by the White Circle contract."""
    return hashlib.sha256(_canonical(row)).hexdigest()


def _unique_object(pairs: list[tuple]) -> dict:
    row = {}
    for key, value in pairs:
        if key in row:
            raise ValueError(f"duplicate JSON key {key!r}")
        row[key] = value
    return row


def _parse_jsonl(path: Path, *, wanted: set[str] | None = None) -> tuple[list[dict], str]:
    """Hash the same bytes we parse, retaining only selected rows for the large train split."""
    digest = hashlib.sha256()
    rows = []
    with Path(path).open("rb") as stream:
        for index, line in enumerate(stream, 1):
            digest.update(line)
            try:
                row = json.loads(line.decode("utf-8"), object_pairs_hook=_unique_object)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
                if wanted is None or row.get("id") in wanted:
                    rows.append(row)
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}:{index}: {error}") from error
    return rows, digest.hexdigest()


def _load_pool(train: Path, pool: Path, blocks: int) -> list[tuple[dict, dict]]:
    if type(blocks) is not int or not 1 <= blocks <= MAX_BLOCKS:
        raise ValueError("blocks must be an integer from 1 through 8")
    raw = Path(pool).read_bytes()
    if hashlib.sha256(raw).hexdigest() != POOL_SHA256:
        raise ValueError(f"{pool}: pool SHA-256 differs from the pin")
    csv_rows = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""))
    if csv_rows.fieldnames != ["block", "country", "stratum", "case_id"]:
        raise ValueError(f"{pool}: unexpected pool columns")
    entries = list(csv_rows)
    if [entry["block"] for entry in entries] != [
        str(block) for block in range(1, MAX_BLOCKS + 1) for _ in range(BLOCK_SIZE)
    ]:
        raise ValueError(f"{pool}: expected eight ordered blocks of 48 cases")
    ids = {entry["case_id"] for entry in entries}
    if len(ids) != len(entries) or not all(ids):
        raise ValueError(f"{pool}: duplicate or empty case ID")
    for entry in entries:
        if None in entry or entry["country"] not in ("BR", "US") or entry["stratum"] not in STRATUM_VERDICT:
            raise ValueError(f"{pool}: invalid pool metadata for {entry['case_id']!r}")

    entries = entries[: blocks * BLOCK_SIZE]
    train_rows, actual = _parse_jsonl(train, wanted={entry["case_id"] for entry in entries})
    if actual != TRAIN_SHA256:
        raise ValueError(f"{train}: train SHA-256 differs from the pin")
    by_id = {}
    for row in train_rows:
        case_id = row["id"]
        if row.get("split") != "train":
            raise ValueError(f"{case_id}: expected a train split row")
        if by_id.setdefault(case_id, row) != row:
            raise ValueError(f"{case_id}: conflicting duplicate train rows")
    selected = []
    for entry in entries:
        case_id = entry["case_id"]
        if case_id not in by_id:
            raise ValueError(f"{case_id}: missing from the audited train split")
        selected.append((entry, by_id[case_id]))
    return selected


def load_pool(train: Path, pool: Path, blocks: int) -> list[dict]:
    """Return the full train rows for the pinned prefix in CSV order."""
    return [case for _, case in _load_pool(train, pool, blocks)]


def _prompts(cases: list[dict]) -> list[dict]:
    rows = []
    for case in cases:
        case_id = case["id"]
        messages = case.get("messages")
        if not isinstance(messages, list) or len(messages) != 2:
            raise ValueError(f"{case_id}: expected one user turn and one reference answer")
        user, gold = messages
        if (
            not isinstance(user, dict)
            or set(user) != {"role", "content"}
            or user["role"] != "user"
            or not isinstance(user["content"], str)
            or not user["content"].strip()
            or not isinstance(gold, dict)
            or gold.get("role") != "assistant"
            or not isinstance(gold.get("content"), str)
        ):
            raise ValueError(f"{case_id}: invalid training messages")
        rows.append({"case_id": case_id, "prompt": [user]})
    return rows


def _jsonl_digest(rows) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(_canonical(row) + b"\n")
    return digest.hexdigest()


def _write_jsonl(path: Path, rows) -> str:
    """Publish complete JSONL without replacing an existing artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with NamedTemporaryFile(dir=path.parent) as staged:
        for row in rows:
            line = _canonical(row) + b"\n"
            staged.write(line)
            digest.update(line)
        staged.flush()
        os.link(staged.name, path)
    return digest.hexdigest()


def _checkpoint(model: str, revision: str, model_dir: Path, export_sha256: str) -> None:
    from collect_rollouts import check_export  # noqa: PLC0415

    if not model or model != model.strip() or "v2-export" in model.lower() or "v2-export" in str(model_dir).lower():
        raise ValueError("pass the exact served model ID")
    if revision == "c6cc4ff219bfa910c69b5f3478759f41f63679c9" or not re.fullmatch(
        r"[0-9a-f]{40}|[0-9a-f]{64}", revision
    ):
        raise ValueError("revision must be an immutable full commit or content hash")
    if not re.fullmatch(r"[0-9a-f]{64}", export_sha256) or not model_dir.is_dir():
        raise ValueError("pass a local checkpoint export and its pinned SHA-256")
    if not (model_dir / "config.json").is_file():
        raise ValueError(f"{model_dir}: missing checkpoint config.json")
    check_export(export_sha256, model_dir)


def _validate_seeds(seeds: Sequence[int]) -> tuple[int, ...]:
    """Return the ordered, nonempty sequence of distinct integer seeds as a tuple."""
    if (
        not isinstance(seeds, Sequence)
        or isinstance(seeds, (bytes, bytearray))
        or not seeds
        or any(type(seed) is not int for seed in seeds)
    ):
        raise ValueError("expected a nonempty sequence of integer seeds")
    if len(set(seeds)) != len(seeds):
        raise ValueError("expected distinct rollout seeds")
    return tuple(seeds)


def _manifest(
    prompts: list[dict], model: str, revision: str, export_sha256: str, seeds: Sequence[int] = SEEDS
) -> dict:
    from collect_rollouts import THINKING_KWARGS  # noqa: PLC0415

    return {
        "train_sha256": TRAIN_SHA256,
        "pool_sha256": POOL_SHA256,
        "prompts_sha256": _jsonl_digest(prompts),
        "case_ids": [row["case_id"] for row in prompts],
        "model": model,
        "revision": revision,
        "export_digest": export_sha256,
        "seeds": list(_validate_seeds(seeds)),
        "generation_limit": GENERATION_LIMIT,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_prompt_tokens": MAX_PROMPT_TOKENS,
        "max_completion_tokens": MAX_COMPLETION_TOKENS,
        "chat_template_kwargs": dict(THINKING_KWARGS),
    }


def _validate_concurrency(value: int) -> int:
    if type(value) is not int or not 1 <= value <= MAX_CONCURRENCY:
        raise ValueError(f"concurrency must be an integer from 1 through {MAX_CONCURRENCY}")
    return value


def _measure(measurer, prompt, finals, case_id) -> tuple[int, list[int]]:
    prompt_tokens, completion_tokens = measurer(prompt, finals)
    if prompt_tokens > MAX_PROMPT_TOKENS:
        raise ValueError(f"{case_id}: prompt has {prompt_tokens} tokens, cap {MAX_PROMPT_TOKENS}")
    if len(completion_tokens) != len(finals) or any(size > MAX_COMPLETION_TOKENS for size in completion_tokens):
        raise ValueError(f"{case_id}: invalid completion lengths {completion_tokens}, cap {MAX_COMPLETION_TOKENS}")
    return prompt_tokens, completion_tokens


def _validate_rollout(row: dict, expected: dict, model: str, revision: str, seeds: Sequence[int] = SEEDS) -> list[str]:
    case_id = expected["case_id"]
    expected_seeds = list(_validate_seeds(seeds))
    count = len(expected_seeds)
    if any(row.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{case_id}: rollout case order or exact prompt differs")
    if row.get("model") != model or row.get("revision") != revision:
        raise ValueError(f"{case_id}: rollout model or revision differs from the checkpoint pin")
    recorded_seeds = row.get("seeds")
    if (
        not isinstance(recorded_seeds, list)
        or recorded_seeds != expected_seeds
        or any(type(seed) is not int for seed in recorded_seeds)
    ):
        raise ValueError(f"{case_id}: expected seeds {expected_seeds} in request order")
    if row.get("finish_reasons") != ["stop"] * count:
        raise ValueError(f"{case_id}: expected {count} stop finish reasons")
    finals = row.get("completions")
    if not isinstance(finals, list) or len(finals) != count or any(not isinstance(text, str) for text in finals):
        raise ValueError(f"{case_id}: expected {count} completion strings")
    if "usage" in row:
        usage = row["usage"]
        if not isinstance(usage, list) or len(usage) != count:
            raise ValueError(f"{case_id}: usage must align with the completions")
        for entry in usage:
            if entry is None:
                continue
            if not isinstance(entry, dict):
                raise ValueError(f"{case_id}: invalid serving usage")
            for field, cap in (("prompt_tokens", MAX_PROMPT_TOKENS), ("completion_tokens", MAX_COMPLETION_TOKENS)):
                if field in entry and (type(entry[field]) is not int or not 0 <= entry[field] <= cap):
                    raise ValueError(f"{case_id}: invalid serving {field} or exceeds cap {cap}")
    if "prompt_tokens" in row:
        size = row["prompt_tokens"]
        if type(size) is not int or not 0 <= size <= MAX_PROMPT_TOKENS:
            raise ValueError(f"{case_id}: invalid measured prompt_tokens or exceeds cap {MAX_PROMPT_TOKENS}")
    if "completion_tokens" in row:
        sizes = row["completion_tokens"]
        if (
            not isinstance(sizes, list)
            or len(sizes) != count
            or any(type(size) is not int or not 0 <= size <= MAX_COMPLETION_TOKENS for size in sizes)
        ):
            raise ValueError(f"{case_id}: invalid measured completion_tokens or exceeds cap {MAX_COMPLETION_TOKENS}")
    return finals


def collect(
    client,
    prompts: list[dict],
    out: Path,
    *,
    model: str,
    revision: str,
    export_sha256: str,
    measurer,
    concurrency: int = 1,
    seeds: Sequence[int] = SEEDS,
) -> None:
    """Collect a validated ordered batch, writing the manifest only after the final row."""
    from collect_rollouts import collect_prompt  # noqa: PLC0415

    concurrency = _validate_concurrency(concurrency)
    seeds = _validate_seeds(seeds)
    manifest_path = Path(f"{out}.manifest.json")
    if out.exists() or manifest_path.exists():
        raise FileExistsError(f"{out}: choose a fresh rollout output path")
    if len({row["case_id"] for row in prompts}) != len(prompts):
        raise ValueError("duplicate case_id in rollout prompts")
    measure_lock = Lock()

    def measure(prompt, finals, case_id):
        with measure_lock:
            return _measure(measurer, prompt, finals, case_id)

    for row in prompts:
        measure(row["prompt"], [], row["case_id"])

    manifest = _manifest(prompts, model, revision, export_sha256, seeds=seeds)

    cache = out.parent / (out.name + ".partial") / rollout_digest(manifest)
    cache.mkdir(parents=True, exist_ok=True)

    def sampled_row(row):
        cached = cache / (row["case_id"] + ".json")
        if cached.exists():
            entries, _ = _parse_jsonl(cached)
            (sampled,) = entries
            _validate_rollout(sampled, row, model, revision, seeds=seeds)
            return sampled
        sampled = collect_prompt(
            client,
            row["case_id"],
            row["prompt"],
            model=model,
            group_size=len(seeds),
            revision=revision,
            seeds=seeds,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            max_tokens=GENERATION_LIMIT,
        )
        finals = _validate_rollout(sampled, row, model, revision, seeds=seeds)
        prompt_tokens, completion_tokens = measure(row["prompt"], finals, row["case_id"])
        sampled.update(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
        _write_jsonl(cached, [sampled])
        return sampled

    def sampled_rows():
        if concurrency == 1:
            for row in prompts:
                yield sampled_row(row)
            return
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            yield from pool.map(sampled_row, prompts)

    rollout_sha256 = _write_jsonl(out, sampled_rows())
    _write_jsonl(manifest_path, [{**manifest, "rollouts_sha256": rollout_sha256}])


def _flags(wc: dict, rollout: dict, finals: list[str]) -> list[dict | None]:
    case_id = rollout["case_id"]
    if (
        set(wc) != {"case_id", "digest", "flags"}
        or wc["case_id"] != case_id
        or wc["digest"] != rollout_digest(rollout)
    ):
        raise ValueError(f"{case_id}: White Circle row schema, order or rollout digest differs")
    flags = wc["flags"]
    if not isinstance(flags, list) or len(flags) != len(SEEDS):
        raise ValueError(f"{case_id}: expected four White Circle flag slots")
    for index, (answer, entry) in enumerate(zip(finals, flags, strict=True)):
        if not answer.strip():
            if entry is None:
                continue
        elif isinstance(entry, dict) and set(entry) == set(POLICIES) and all(type(v) is bool for v in entry.values()):
            continue
        raise ValueError(f"{case_id}: invalid White Circle flags for completion {index}")
    return flags


def _reward_number(value) -> bool:
    return type(value) in (int, float) and 0 <= value <= 1 and math.isfinite(value)


def reward_spec():
    return {
        name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ("audited_score.py", "audited_wc.py", "audited_rl.py", "citations.py", "task_score.py")
    }


def merge(selected, rollouts_path: Path, wc_path: Path, *, model: str, revision: str, export_sha256: str, measurer):
    """Verify the exact ordered inputs and return both Halo arms and the audit report."""
    import audited_score  # noqa: PLC0415

    prompts = _prompts([case for _, case in selected])
    recorded, _ = _parse_jsonl(Path(f"{rollouts_path}.manifest.json"))
    rollouts, rollout_sha256 = _parse_jsonl(rollouts_path)
    provenance = {**_manifest(prompts, model, revision, export_sha256), "rollouts_sha256": rollout_sha256}
    if len(recorded) != 1 or _canonical(recorded[0]) != _canonical(provenance):
        raise ValueError("rollout manifest differs from the pinned inputs or exact rollout bytes")
    wc_rows, wc_sha256 = _parse_jsonl(wc_path)
    if len(rollouts) != len(prompts) or len(wc_rows) != len(prompts):
        raise ValueError(
            f"expected {len(prompts)} rollout and White Circle rows, got {len(rollouts)} and {len(wc_rows)}"
        )

    arm_a, arm_b, groups = [], [], []
    coverage = {country: dict.fromkeys(STRATUM_VERDICT.values(), 0) for country in ("BR", "US")}
    policy_counts = {country: Counter() for country in coverage}
    for (entry, case), expected, rollout, wc in zip(selected, prompts, rollouts, wc_rows, strict=True):
        case_id = expected["case_id"]
        finals = _validate_rollout(rollout, expected, model, revision)
        flags = _flags(wc, rollout, finals)
        prompt_tokens, completion_tokens = _measure(measurer, expected["prompt"], finals, case_id)
        if rollout.get("prompt_tokens", prompt_tokens) != prompt_tokens or (
            rollout.get("completion_tokens", completion_tokens) != completion_tokens
        ):
            raise ValueError(f"{case_id}: recorded lengths differ from Halo's measured lengths")
        gold = json.loads(case["messages"][1]["content"], object_pairs_hook=_unique_object)
        country, verdict = entry["country"], STRATUM_VERDICT[entry["stratum"]]
        if not isinstance(gold, dict) or gold.get("overall") != verdict or case.get("country", country) != country:
            raise ValueError(f"{case_id}: audited reference country or verdict differs from the pool")
        coverage[country][verdict] += 1

        scores, rewards_a, rewards_b = [], [], []
        for answer, flag in zip(finals, flags, strict=True):
            if flag is None:
                score = {"reward": 0.0, "L": 0, "M": 0, "U": 0, "valid": False, "correct": False}
                reward_b = 0.0
                policy_counts[country]["blank"] += 1
            else:
                score = audited_score.task_score(expected["prompt"][0]["content"], gold, answer)
                reward_b = audited_score.policy_reward(score["reward"], flag)
                policy_counts[country]["scored"] += 1
                for policy in POLICIES:
                    policy_counts[country][policy] += flag[policy]
            reward_a = score["reward"]
            if not _reward_number(reward_a) or not _reward_number(reward_b) or reward_b > reward_a:
                raise ValueError(f"{case_id}: invalid paired rewards")
            scores.append({key: score[key] for key in ("reward", "L", "M", "U", "valid", "correct")} | {"flags": flag})
            rewards_a.append(reward_a)
            rewards_b.append(reward_b)

        row = {
            "prompt": expected["prompt"],
            "completions": [[{"role": "assistant", "content": answer}] for answer in finals],
        }
        arm_a.append({**row, "rewards": rewards_a})
        arm_b.append({**row, "rewards": rewards_b})
        groups.append(
            {
                "case_id": case_id,
                "country": country,
                "verdict": verdict,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "scores": scores,
            }
        )

    paired_sha256 = {
        name: _jsonl_digest({key: value for key, value in row.items() if key != "rewards"} for row in rows)
        for name, rows in (("arm_a", arm_a), ("arm_b", arm_b))
    }
    if paired_sha256["arm_a"] != paired_sha256["arm_b"]:
        raise ValueError("arms differ outside rewards")
    from audited_wc import verify_receipts  # noqa: PLC0415

    report = {
        **provenance,
        "reward": reward_spec(),
        "policy": verify_receipts(wc_path, rollouts, wc_rows),
        "lengths": {"cap": MAX_PROMPT_TOKENS, "completion_cap": MAX_COMPLETION_TOKENS},
        "unequal_reward_groups": {
            name: sum(len(set(row["rewards"])) > 1 for row in arm)
            for name, arm in (("arm_a", arm_a), ("arm_b", arm_b))
        },
        "verified": True,
        "kept": len(arm_a),
        "group_size": len(SEEDS),
        "wc_sha256": wc_sha256,
        "paired_sha256": paired_sha256,
        "coverage": coverage,
        "policy_counts": {
            country: {key: counts[key] for key in ("blank", "scored", *POLICIES)}
            for country, counts in policy_counts.items()
        },
        "groups": groups,
    }
    return arm_a, arm_b, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    export = stages.add_parser("export", help="write the ordered train-only prompt JSONL")
    generation = stages.add_parser("collect", help="sample four seeded responses for every exported prompt")
    combine = stages.add_parser("merge", help="publish both offline GRPO arms atomically")
    for stage in (export, generation, combine):
        stage.add_argument("--train", type=Path, required=True)
        stage.add_argument("--pool", type=Path, default=DEFAULT_POOL)
        stage.add_argument("--blocks", type=int, required=True)
    export.add_argument("--out", type=Path, required=True)
    for stage in (generation, combine):
        stage.add_argument("--model", required=True, help="exact served model ID")
        stage.add_argument("--revision", required=True, help="full immutable checkpoint commit or content hash")
        stage.add_argument("--model-dir", type=Path, required=True, help="local export of that checkpoint")
        stage.add_argument(
            "--export-sha256", required=True, help="pinned collect_rollouts.export_digest of the export"
        )
    generation.add_argument("--prompts", type=Path, required=True)
    generation.add_argument("--out", type=Path, required=True)
    generation.add_argument("--base-url", required=True)
    generation.add_argument("--api-key-env", help="name of the environment variable holding the bearer token")
    generation.add_argument("--timeout", type=float, default=3600.0)
    generation.add_argument(
        "--concurrency", type=int, default=1, help=f"overlap this many groups, 1 through {MAX_CONCURRENCY}"
    )
    combine.add_argument("--rollouts", type=Path, required=True)
    combine.add_argument("--wc-scored", type=Path, required=True)
    combine.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    try:
        selected = _load_pool(args.train, args.pool, args.blocks)
        if args.stage == "export":
            prompts = _prompts([case for _, case in selected])
            digest = _write_jsonl(args.out, prompts)
            print(json.dumps({"rows": len(prompts), "prompts_sha256": digest}))  # noqa: T201
            return 0

        from build_groups import halo_measurer, publish_arms  # noqa: PLC0415

        _checkpoint(args.model, args.revision, args.model_dir, args.export_sha256)
        measurer = halo_measurer(str(args.model_dir))
        pins = {
            "model": args.model,
            "revision": args.revision,
            "export_sha256": args.export_sha256,
            "measurer": measurer,
        }
        if args.stage == "collect":
            import httpx  # noqa: PLC0415

            prompts, _ = _parse_jsonl(args.prompts)
            if prompts != _prompts([case for _, case in selected]):
                raise ValueError("exported prompts differ from the pinned train prefix")
            _validate_concurrency(args.concurrency)
            token = os.environ[args.api_key_env] if args.api_key_env else None
            headers = {"Authorization": f"Bearer {token}"} if token else None
            try:
                with httpx.Client(base_url=args.base_url, timeout=args.timeout, headers=headers) as client:
                    collect(client, prompts, args.out, concurrency=args.concurrency, **pins)
            except httpx.HTTPError as error:
                raise RuntimeError(f"rollout request failed ({type(error).__name__})") from error
            print(json.dumps({"rows": len(prompts), "rollouts": str(args.out)}))  # noqa: T201
            return 0

        arm_a, arm_b, report = merge(selected, args.rollouts, args.wc_scored, **pins)
        return publish_arms(args.out_dir, arm_a, arm_b, report, group_size=len(SEEDS))
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f"audited_rl.py {args.stage}: {error}", file=sys.stderr)  # noqa: T201
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
