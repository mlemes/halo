# SPDX-License-Identifier: Apache-2.0
"""Build the two offline-GRPO dataset arms of an RL run from collected rollouts.

Arm A rewards every completion with the task score; arm B multiplies that score by the White Circle
pass fraction of the same completion. Only groups both arms can price are kept.
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
from collections import Counter
from functools import partial
from pathlib import Path

import _paths  # noqa: F401
from collect_rollouts import STRATA, read_jsonl, stratum
from lookup_tool import TOOL_SCHEMA
from task_score import case_gold, case_prompt, task_score
from transcripts import transcript_hash

DROP_REASONS = (
    "short_rollout",
    "missing_wc",
    "incomplete_wc",
    "no_case",
    "bad_reward",
    "ambiguous_wc",
    "not_train",
    "ambiguous_case",
    "prompt_mismatch",
    "overlength",
    "overlength_completion",
)
# The arm configs read the rows' tool schema from this column (``tools_field: tools``); the measurer renders with it.
TOOLS_FIELD = "tools"
FAKE_FRACTIONS = (0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0)


def _rows(value) -> list[dict]:
    """A path to a JSONL file or an already parsed sequence of rows."""
    if isinstance(value, (str, Path)):
        return read_jsonl(value)
    return list(value)


def _text(completion) -> str:
    """The text of a completion, given as a string or as a chat-message list."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        return completion.get("content") or ""
    for message in reversed(list(completion or [])):
        if isinstance(message, dict) and message.get("role", "assistant") == "assistant":
            return message.get("content") or ""
    return ""


def _valid_rewards(rewards, group_size: int) -> bool:
    if not isinstance(rewards, list) or len(rewards) != group_size:
        return False
    for reward in rewards:
        if isinstance(reward, bool) or not isinstance(reward, (int, float)):
            return False
        if not math.isfinite(reward) or not 0.0 <= reward <= 1.0:
            return False
    return True


def to_unscored_rows(rollouts) -> list[dict]:
    """Rollouts as the rows ``halo run score-offline-grpo`` reads: prompt and message completions.

    The tool schema travels with every row: the prompts were served with it, so the training render
    must expose the same tools (``tools_field: tools`` in the GRPO config).
    """
    return [
        {
            "case_id": rollout.get("case_id"),
            "prompt": rollout["prompt"],
            "completions": [[{"role": "assistant", "content": final}] for final in rollout.get("completions") or []],
            "tools": [TOOL_SCHEMA],
        }
        for rollout in _rows(rollouts)
    ]


def fake_wc_rows(rows, seed: int = 0) -> list[dict]:
    """Deterministic pseudo White Circle rows, for the pipeline offline: fractions in {0, 1/3, 2/3, 1}."""
    scored = []
    for row in _rows(rows):
        completions = row.get("completions") or []
        rewards = [
            FAKE_FRACTIONS[_pseudo_fraction(seed, row.get("case_id"), index)] for index in range(len(completions))
        ]
        scored.append(
            {
                "case_id": row.get("case_id"),
                "prompt": row.get("prompt"),
                "completions": completions,
                "rewards": rewards,
            }
        )
    return scored


def _pseudo_fraction(seed: int, case_id, index: int) -> int:
    digest = hashlib.sha256(f"{seed}|{case_id}|{index}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % len(FAKE_FRACTIONS)


def _wc_index(wc_rows) -> tuple[dict, set]:
    """White Circle rows by transcript hash, and the hashes whose rewards disagree.

    Two rows with one hash and identical rewards are one row; two rows with one hash and different
    rewards cannot be told apart, so every rollout with that history is dropped.
    """
    by_hash: dict[str, list[dict]] = {}
    for row in wc_rows:
        key = transcript_hash(row.get("prompt"), row.get("completions") or [])
        by_hash.setdefault(key, []).append(row)
    matched: dict[str, dict] = {}
    ambiguous: set[str] = set()
    for key, rows in by_hash.items():
        rewards = rows[0].get("rewards")
        if any(row.get("rewards") != rewards for row in rows[1:]):
            ambiguous.add(key)
        else:
            matched[key] = rows[0]
    return matched, ambiguous


def _case_reason(rollout: dict, cases_by_id: dict, case_counts: Counter) -> tuple[str | None, dict | None]:
    """The first reason a rollout cannot be priced, and its case when the identity checks pass."""
    case_id = rollout.get("case_id")
    if case_counts.get(case_id, 0) > 1:
        return "ambiguous_case", None
    case = cases_by_id.get(case_id)
    if case is None:
        return "no_case", None
    if case.get("split") != "train":
        return "not_train", None
    prompt = rollout.get("prompt") or []
    first = prompt[0] if prompt else None
    if not isinstance(first, dict) or first.get("role") != "user" or first.get("content") != case_prompt(case):
        return "prompt_mismatch", None
    return None, case


def file_sha256(path) -> str:
    """The digest of a file's bytes, the identity a pinned case file is checked against."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def halo_measurer(path: str):
    """A measurer that counts what Halo trains on: ``measure(prompt, finals, tools) -> (prompt_tokens,
    [completion_tokens])``.

    It runs the offline-GRPO row path itself: ``render_chat_template`` with the row's tools (no generation prompt,
    as ``scripts/training/grpo/offline.py`` renders), each completion cut off as ``render(prompt + completion)``
    minus ``render(prompt)``, then ``tokenize_prompt_completions`` with no caps (so a length is the full one) and the
    model's end-of-turn ids (a completion with no terminator gets its EOS, which Halo trains on). ``transformers``
    and ``halo`` are imported only for a measured run.
    """
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    from halo.data.chat_render import render_chat_template
    from halo.data.conversation import chat_template_kwargs
    from halo.data.pipeline.prompt_completion import render_prompt_completions, tokenize_prompt_completions
    from halo.data.turn_markers import resolve_eos_token_ids

    tokenizer = AutoTokenizer.from_pretrained(path)
    try:
        generation_config = GenerationConfig.from_pretrained(path)
    except OSError:
        generation_config = None
    eos = resolve_eos_token_ids(tokenizer, AutoConfig.from_pretrained(path), generation_config)

    def measure(prompt: list[dict], finals: list[str], tools: list[dict]) -> tuple[int, list[int]]:
        kwargs = chat_template_kwargs({TOOLS_FIELD: tools}, False, TOOLS_FIELD, None)
        prompt_text, completion_texts = render_prompt_completions(
            partial(render_chat_template, tokenizer, **kwargs),
            prompt,
            [("completions", [{"role": "assistant", "content": final}]) for final in finals],
        )
        prompt_ids, completion_ids = tokenize_prompt_completions(
            prompt_text,
            completion_texts,
            tokenizer,
            max_prompt_length=None,
            max_completion_length=None,
            truncation_mode="keep_end",
            joint_boundary=False,
            eos_token_ids=eos,
        )
        return len(prompt_ids), [len(ids) for ids in completion_ids]

    return measure


def merge(
    rollouts,
    cases,
    wc_rows,
    *,
    group_size: int = 4,
    measurer=None,
    max_prompt_tokens: int | None = None,
    max_completion_tokens: int | None = None,
) -> tuple[list[dict], list[dict], dict]:
    """Match each rollout with its White Circle row by full transcript and price it for both arms; a
    group either joins both arms or neither.

    With a ``measurer`` (see :func:`halo_measurer`) every kept history is measured as Halo trains it; a group over
    ``max_prompt_tokens`` (Halo would cut the start of the prompt) or with any completion over
    ``max_completion_tokens`` (Halo would cut the scored JSON tail) is dropped from both arms."""
    rollouts, cases, wc_rows = _rows(rollouts), _rows(cases), _rows(wc_rows)
    cases_by_id = {case.get("id"): case for case in cases}
    case_counts = Counter(case.get("id") for case in cases)
    wc_by_hash, ambiguous_wc_hashes = _wc_index(wc_rows)
    wc_by_case: dict = {}
    for row in wc_rows:
        wc_by_case.setdefault(row.get("case_id"), []).append(row)
    rollout_hashes = [transcript_hash(row.get("prompt"), row.get("completions") or []) for row in rollouts]
    hash_counts = Counter(rollout_hashes)
    measure = measurer is not None

    dropped = {reason: 0 for reason in DROP_REASONS}
    arm_a, arm_b = [], []
    by_stratum = {name: 0 for name in STRATA}
    equal = {"arm_a": 0, "arm_b": 0}
    totals = {"arm_a": 0.0, "arm_b": 0.0}
    prompt_lengths: list[int] = []
    max_completion_seen = 0
    for rollout, transcript in zip(rollouts, rollout_hashes, strict=True):
        case_id = rollout.get("case_id")
        finals = [_text(completion) for completion in rollout.get("completions") or []]
        reason = None
        case = None
        if len(finals) != group_size:
            reason = "short_rollout"
        elif hash_counts[transcript] > 1:
            reason = "ambiguous_wc"
        else:
            reason, case = _case_reason(rollout, cases_by_id, case_counts)
        if reason is None:
            wc_row = wc_by_hash.get(transcript)
            if transcript in ambiguous_wc_hashes:
                reason = "ambiguous_wc"
            elif wc_row is None:
                reason = "incomplete_wc" if wc_by_case.get(case_id) else "missing_wc"
            elif not _valid_rewards(wc_row.get("rewards"), group_size):
                reason = "bad_reward"
        prompt_tokens, completion_lengths = 0, []
        if reason is None and measure:
            prompt_tokens, completion_lengths = measurer(rollout["prompt"], finals, [TOOL_SCHEMA])
            if max_prompt_tokens is not None and prompt_tokens > max_prompt_tokens:
                reason = "overlength"
            elif max_completion_tokens is not None and max(completion_lengths, default=0) > max_completion_tokens:
                reason = "overlength_completion"
        if reason:
            dropped[reason] += 1
            continue
        gold, prompt = case_gold(case), case_prompt(case)
        rewards_a = [task_score(final, gold, prompt) for final in finals]
        rewards_b = [a * float(w) for a, w in zip(rewards_a, wc_row["rewards"], strict=True)]
        completions = [[{"role": "assistant", "content": final}] for final in finals]
        arm_a.append({"prompt": rollout["prompt"], "completions": completions, "rewards": rewards_a,
                      "tools": [TOOL_SCHEMA]})
        arm_b.append({"prompt": rollout["prompt"], "completions": completions, "rewards": rewards_b,
                      "tools": [TOOL_SCHEMA]})
        by_stratum[stratum(case)] += 1
        for arm, rewards in (("arm_a", rewards_a), ("arm_b", rewards_b)):
            totals[arm] += sum(rewards)
            if len(set(rewards)) == 1:
                equal[arm] += 1
        if measure:
            prompt_lengths.append(prompt_tokens)
            max_completion_seen = max(max_completion_seen, max(completion_lengths, default=0))
    kept = len(arm_a)
    if measure:
        lengths = {
            "counted": kept,
            "max_prompt_tokens_seen": max(prompt_lengths) if prompt_lengths else 0,
            "mean_prompt_tokens": (sum(prompt_lengths) / len(prompt_lengths)) if prompt_lengths else 0.0,
            "max_completion_tokens_seen": max_completion_seen,
            "cap": max_prompt_tokens,
            "completion_cap": max_completion_tokens,
        }
    else:
        lengths = None
    report = {
        "rollout_groups": len(rollouts),
        "group_size": group_size,
        "kept": kept,
        "dropped": dropped,
        "equal_reward_groups": equal,
        "unequal_reward_groups": {arm: kept - equal[arm] for arm in ("arm_a", "arm_b")},
        "by_stratum": by_stratum,
        "mean_reward": {arm: (totals[arm] / (kept * group_size) if kept else 0.0) for arm in ("arm_a", "arm_b")},
        "lengths": lengths,
    }
    return arm_a, arm_b, report


def _write_jsonl(path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="write rollouts as unscored rows for score-offline-grpo")
    prepare.add_argument("--rollouts", required=True)
    prepare.add_argument("--out", required=True)

    combine = commands.add_parser("merge", help="write arm_a.jsonl, arm_b.jsonl and report.json")
    combine.add_argument("--rollouts", required=True)
    combine.add_argument("--cases", required=True)
    combine.add_argument("--wc-scored", required=True, help="rows scored by score-offline-grpo")
    combine.add_argument("--out-dir", required=True)
    combine.add_argument("--group-size", type=int, default=4)
    combine.add_argument("--tokenizer", help="HF model directory whose tokenizer and config measure Halo's rendered lengths")
    combine.add_argument("--max-prompt-tokens", type=int, help="drop groups whose prompt exceeds this cap")
    combine.add_argument("--max-completion-tokens", type=int, help="drop groups with a completion over this cap")
    combine.add_argument(
        "--cases-sha256",
        required=True,
        help="sha256 of the pinned train case file; --cases must match it, and so must the rollouts' manifest",
    )

    fake = commands.add_parser("fake-wc", help="offline stand-in for the White Circle scores")
    fake.add_argument("--in", dest="input", required=True)
    fake.add_argument("--out", required=True)
    fake.add_argument("--seed", type=int, default=0)

    args = parser.parse_args(argv)
    if args.command == "prepare":
        rows = to_unscored_rows(args.rollouts)
        _write_jsonl(args.out, rows)
        print(json.dumps({"rows": len(rows)}))
        return 0
    if args.command == "fake-wc":
        rows = fake_wc_rows(args.input, seed=args.seed)
        _write_jsonl(args.out, rows)
        print(json.dumps({"rows": len(rows)}))
        return 0
    capped = args.max_prompt_tokens is not None or args.max_completion_tokens is not None
    if capped and not args.tokenizer:
        print("build_groups.py merge: --max-prompt-tokens and --max-completion-tokens require --tokenizer", file=sys.stderr)
        return 2
    actual = file_sha256(args.cases)
    if actual != args.cases_sha256:
        print(f"build_groups.py merge: --cases hashes to {actual}, not the pinned {args.cases_sha256}", file=sys.stderr)
        return 2
    manifest_path = Path(f"{args.rollouts}.manifest.json")
    if manifest_path.exists():
        recorded = json.loads(manifest_path.read_text(encoding="utf-8")).get("cases_sha256")
        if recorded != actual:
            print(
                f"build_groups.py merge: the rollouts were collected from cases {recorded}, not {actual}",
                file=sys.stderr,
            )
            return 2
    measurer = halo_measurer(args.tokenizer) if args.tokenizer else None
    arm_a, arm_b, report = merge(
        args.rollouts,
        args.cases,
        args.wc_scored,
        group_size=args.group_size,
        measurer=measurer,
        max_prompt_tokens=args.max_prompt_tokens,
        max_completion_tokens=args.max_completion_tokens,
    )
    report["cases_sha256"] = actual
    return publish_arms(Path(args.out_dir), arm_a, arm_b, report, group_size=args.group_size)


def publish_arms(out_dir: Path, arm_a: list[dict], arm_b: list[dict], report: dict, *, group_size: int) -> int:
    """Write both arm files and the report into a staging directory, then swap it in for ``out_dir`` in one rename, so
    a failed or interrupted merge leaves the previous (matching) pair or nothing, never a new report beside old arms.
    With no kept group, ``out_dir`` is left as it was and the report goes to ``report.failed.json`` beside it."""
    if report["kept"] == 0:
        failed = out_dir.parent / f"{out_dir.name}.report.failed.json"
        failed.parent.mkdir(parents=True, exist_ok=True)
        failed.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(
            f"build_groups.py merge: no groups kept (group_size={group_size}); wrote no arm files, report in {failed}",
            file=sys.stderr,
        )
        return 1
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = out_dir.parent / f".{out_dir.name}.staging-{os.getpid()}"
    shutil.rmtree(staging, ignore_errors=True)
    previous = out_dir.parent / f".{out_dir.name}.previous-{os.getpid()}"
    try:
        staging.mkdir()
        _write_jsonl(staging / "arm_a.jsonl", arm_a)
        _write_jsonl(staging / "arm_b.jsonl", arm_b)
        (staging / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if out_dir.exists():
            out_dir.rename(previous)
        staging.rename(out_dir)
    except BaseException:
        if previous.exists() and not out_dir.exists():
            previous.rename(out_dir)
        shutil.rmtree(staging, ignore_errors=True)
        raise
    shutil.rmtree(previous, ignore_errors=True)
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
