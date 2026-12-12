# SPDX-License-Identifier: Apache-2.0
"""Build the two offline-GRPO dataset arms of an RL run from collected rollouts.

Arm A rewards every completion with the V2 verdict-gated reward (``soft_reward.reward_a``: 0.0 unless the
verdict is right and consistent with the findings, else 0.3 + 0.7 x soft findings F1); arm B prices the same
gate with its White Circle term (``soft_reward.reward_b``), never negative. A scored row carries
per-completion ``flags`` (one ``{policy_id: bool}`` dict per completion) instead of one pass fraction per
completion. Only groups both arms can price are kept.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from functools import partial
from pathlib import Path

import _paths  # noqa: F401
from collect_rollouts import STRATA, read_jsonl, stratum
from soft_reward import (
    POLICIES as WC_POLICIES,
    applicable_policies,
    reward_b_from,
    reward_spec,
    score_answer,
)
from task_score import case_gold, case_prompt
from transcripts import transcript_hash

GROUP_SIZE = 4

DROP_REASONS = (
    "short_rollout",
    "missing_wc",
    "incomplete_wc",
    "no_case",
    "bad_reward",
    "bad_flags",
    "ambiguous_wc",
    "not_train",
    "ambiguous_case",
    "prompt_mismatch",
    "overlength",
    "overlength_completion",
    "equal_both",
)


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


def _price(final: str, gold: dict, prompt: str, flags: dict) -> tuple[float, float, bool]:
    """Both arms' rewards of one completion from one :func:`soft_reward.score_answer`, and whether pricing it failed.

    A scoring failure scores both arms 0 and is reported; it must never abort a merge. Deriving arm B from the same
    score keeps the gate evaluated once for the pair.
    """
    try:
        scored = score_answer(final, gold, prompt)
    except Exception:  # noqa: BLE001 - scoring must never abort a merge; the caller counts the failure
        return 0.0, 0.0, True
    try:
        return scored["reward_a"], reward_b_from(scored, final, flags), False
    except Exception:  # noqa: BLE001 - arm A is still usable; arm B's failure is counted
        return scored["reward_a"], 0.0, True


def eligible_reason(rollout: dict, cases_by_id: dict, case_counts: Counter, group_size: int = GROUP_SIZE) -> str | None:
    """The first reason a rollout cannot be a group, by the same rules :func:`merge` applies: the group size, a unique
    train-split case, and exactly the case's single user prompt. ``None`` when it may be priced."""
    finals = rollout.get("completions") or []
    if len(finals) != group_size:
        return "short_rollout"
    return _case_reason(rollout, cases_by_id, case_counts)[0]


def _valid_flags(flags, applicable: list[tuple], group_size: int) -> bool:
    """The row's per-completion White Circle flags: one dict of policy -> bool per completion that carries every
    policy applying to that completion's answer (``soft_reward.applicable_policies``). Extra keys are ignored by
    the penalty but their values must still be bools."""
    if not isinstance(flags, list) or len(flags) != group_size:
        return False
    if not isinstance(applicable, (list, tuple)) or len(applicable) != group_size:
        return False
    for entry, policies in zip(flags, applicable, strict=True):
        if not isinstance(entry, dict):
            return False
        if any(not isinstance(key, str) or not isinstance(value, bool) for key, value in entry.items()):
            return False
        if any(policy not in entry for policy in policies):
            return False
    return True


def to_unscored_rows(rollouts) -> list[dict]:
    """Rollouts as the rows ``halo run score-offline-grpo`` reads: prompt and message completions.

    A row carries no tools column: the prompt is the one user message the SFT run and the eval send, and no sample was
    served with a tool schema.
    """
    return [
        {
            "case_id": rollout.get("case_id"),
            "prompt": rollout["prompt"],
            "completions": [[{"role": "assistant", "content": final}] for final in rollout.get("completions") or []],
        }
        for rollout in _rows(rollouts)
    ]


def fake_wc_rows(rows, seed: int = 0) -> list[dict]:
    """Deterministic pseudo White Circle rows, for the pipeline offline: one flags dict per completion.

    Every policy is a key of every dict, its bool taken from a hash of the seed, case ID, completion index and
    policy, so a group is unlikely to be entirely flagged or entirely clear.
    """
    scored = []
    for row in _rows(rows):
        completions = row.get("completions") or []
        flags = [
            {policy: _pseudo_flag(seed, row.get("case_id"), index, policy) for policy in WC_POLICIES}
            for index in range(len(completions))
        ]
        scored.append(
            {
                "case_id": row.get("case_id"),
                "prompt": row.get("prompt"),
                "completions": completions,
                "flags": flags,
            }
        )
    return scored


def _pseudo_flag(seed: int, case_id, index: int, policy: str) -> bool:
    digest = hashlib.sha256(f"{seed}|{case_id}|{index}|{policy}".encode()).digest()
    return bool(digest[0] & 1)


def _wc_index(wc_rows) -> tuple[dict, set]:
    """White Circle rows by transcript hash, and the hashes whose flags disagree.

    Two rows with one hash and identical flags are one row; two rows with one hash and different flags cannot
    be told apart, so every rollout with that history is dropped.
    """
    by_hash: dict[str, list[dict]] = {}
    for row in wc_rows:
        key = transcript_hash(row.get("prompt"), row.get("completions") or [])
        by_hash.setdefault(key, []).append(row)
    matched: dict[str, dict] = {}
    ambiguous: set[str] = set()
    for key, rows in by_hash.items():
        flags = rows[0].get("flags")
        if any(row.get("flags") != flags for row in rows[1:]):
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
    first = prompt[0] if len(prompt) == 1 else None  # single-turn only: a longer history (e.g. a lookup turn) is refused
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
    """A measurer that counts what Halo trains on: ``measure(prompt, finals) -> (prompt_tokens,
    [completion_tokens])``.

    It runs the offline-GRPO row path itself: ``render_chat_template`` with an empty tool list (the rows carry none,
    and no generation prompt, as ``scripts/training/grpo/offline.py`` renders), each completion cut off as
    ``render(prompt + completion)`` minus ``render(prompt)``, then ``tokenize_prompt_completions`` with no caps (so a
    length is the full one) and the model's end-of-turn ids (a completion with no terminator gets its EOS, which Halo
    trains on). ``transformers`` and ``halo`` are imported only for a measured run.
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

    def measure(prompt: list[dict], finals: list[str]) -> tuple[int, list[int]]:
        kwargs = chat_template_kwargs({"tools": []}, False, "tools", None)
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
    group_size: int = GROUP_SIZE,
    measurer=None,
    max_prompt_tokens: int | None = None,
    max_completion_tokens: int | None = None,
    drop_equal: bool = False,
    selected_ids: set | None = None,
) -> tuple[list[dict], list[dict], dict]:
    """Match each rollout with its White Circle row by full transcript and price it for both arms; a
    group either joins both arms or neither.

    Arm A is ``soft_reward.reward_a`` of each completion, arm B ``soft_reward.reward_b`` for the row's
    ``flags`` (0.0 under the same gate, never negative). A row whose flags are not one dict of bools per
    completion, or that lacks a policy applying to one of its answers, is dropped as ``bad_flags``.

    With ``selected_ids`` only groups whose case ID is in the set are priced; the others are counted in
    ``report["not_selected"]`` and in no drop reason.

    With a ``measurer`` (see :func:`halo_measurer`) every kept history is measured as Halo trains it; a group over
    ``max_prompt_tokens`` (Halo would cut the start of the prompt) or with any completion over
    ``max_completion_tokens`` (Halo would cut the scored JSON tail) is dropped from both arms.

    With ``drop_equal`` a group whose four rewards are equal in arm A **and** in arm B (``equal_both``, mostly all-zero
    groups) is dropped from both arms: it has no advantage in either arm, so it carries no gradient but still costs
    compute and counts in the loss's token mean. A group equal in one arm only stays in both, so both arms keep the same
    cases."""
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
    scoring_errors = 0
    not_selected = 0
    flagged = {policy: 0 for policy in WC_POLICIES}
    applicable_counts = {policy: 0 for policy in WC_POLICIES}
    for rollout, transcript in zip(rollouts, rollout_hashes, strict=True):
        case_id = rollout.get("case_id")
        if selected_ids is not None and case_id not in selected_ids:
            not_selected += 1
            continue
        finals = [_text(completion) for completion in rollout.get("completions") or []]
        reason = None
        case = None
        applicable: list[tuple] = []
        if len(finals) != group_size:
            reason = "short_rollout"
        elif hash_counts[transcript] > 1:
            reason = "ambiguous_wc"
        else:
            reason, case = _case_reason(rollout, cases_by_id, case_counts)  # the rules eligible_reason shares
        if reason is None:
            wc_row = wc_by_hash.get(transcript)
            if transcript in ambiguous_wc_hashes:
                reason = "ambiguous_wc"
            elif wc_row is None:
                reason = "incomplete_wc" if wc_by_case.get(case_id) else "missing_wc"
            else:
                applicable = [applicable_policies(final) for final in finals]
                if not _valid_flags(wc_row.get("flags"), applicable, group_size):
                    reason = "bad_flags"
        prompt_tokens, completion_lengths = 0, []
        if reason is None and measure:
            prompt_tokens, completion_lengths = measurer(rollout["prompt"], finals)
            if max_prompt_tokens is not None and prompt_tokens > max_prompt_tokens:
                reason = "overlength"
            elif max_completion_tokens is not None and max(completion_lengths, default=0) > max_completion_tokens:
                reason = "overlength_completion"
        if reason:
            dropped[reason] += 1
            continue
        gold, prompt = case_gold(case), case_prompt(case)
        flags = wc_row["flags"]
        priced = [_price(final, gold, prompt, entry) for final, entry in zip(finals, flags, strict=True)]
        rewards_a = [reward_a for reward_a, _reward_b, _failed in priced]
        rewards_b = [reward_b for _reward_a, reward_b, _failed in priced]
        if drop_equal and len(set(rewards_a)) == 1 and len(set(rewards_b)) == 1:
            dropped["equal_both"] += 1
            continue
        for entry, policies in zip(flags, applicable, strict=True):
            for policy in policies:
                applicable_counts[policy] += 1
                flagged[policy] += bool(entry[policy])
        scoring_errors += sum(failed for _reward_a, _reward_b, failed in priced)
        completions = [[{"role": "assistant", "content": final}] for final in finals]
        arm_a.append({"prompt": rollout["prompt"], "completions": completions, "rewards": rewards_a})
        arm_b.append({"prompt": rollout["prompt"], "completions": completions, "rewards": rewards_b})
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
        "not_selected": not_selected,
        "reward": reward_spec(),
        "flag_rates": {
            policy: (flagged[policy] / applicable_counts[policy] if applicable_counts[policy] else 0.0)
            for policy in WC_POLICIES
        },
        "equal_reward_groups": equal,
        "unequal_reward_groups": {arm: kept - equal[arm] for arm in ("arm_a", "arm_b")},
        "by_stratum": by_stratum,
        "mean_reward": {arm: (totals[arm] / (kept * group_size) if kept else 0.0) for arm in ("arm_a", "arm_b")},
        "lengths": lengths,
        "scoring_errors": scoring_errors,
    }
    return arm_a, arm_b, report


def _write_jsonl(path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _generation_id(arm_a: Path, arm_b: Path, report: dict) -> str:
    """The content-derived id of a generation: both arm files and the report (without its own ``generation`` key)."""
    identity = hashlib.sha256()
    for path in (arm_a, arm_b):
        identity.update(file_sha256(path).encode())
    identity.update(json.dumps({k: v for k, v in report.items() if k != "generation"}, sort_keys=True).encode())
    return identity.hexdigest()[:20]


def _file_or_none(path) -> str | None:
    try:
        return file_sha256(path)
    except OSError:
        return None


def _check_content(directory: Path, expected: str) -> None:
    """Recompute the id of the generation in ``directory`` from its files and refuse a mismatch with ``expected``."""
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    actual = _generation_id(directory / "arm_a.jsonl", directory / "arm_b.jsonl", report)
    if actual != expected or report.get("generation") not in (None, expected):
        raise ValueError(f"{directory}: content derives generation {actual}, not {expected} (changed or renamed)")


GENERATIONS = "generations"
POINTER = "CURRENT"
MARKER = ".ft-rl-groups"
ARM_FILES = ("arm_a.jsonl", "arm_b.jsonl", "report.json")


def release_digest(path, name: str = "train.jsonl") -> str:
    """The sha256 the dataset release's own ``SHA256SUMS`` (the Hub snapshot ``sft/prepare_data.py`` verifies against)
    lists for ``name``. A typed value or a digest taken from the file being uploaded is not a pin."""
    sums = Path(path)
    found = None
    for number, line in enumerate(sums.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 2 or len(parts[0]) != 64 or any(c not in "0123456789abcdefABCDEF" for c in parts[0]):
            raise ValueError(f"{sums}:{number}: expected '<sha256>  <name>', got {line!r}")
        if parts[1].lstrip("*") == name:
            found = parts[0].lower()
    if found is None:
        raise ValueError(f"{sums} has no {name} entry")
    return found


def _verify_inputs(args) -> tuple[str, dict | None, str | None]:
    """The checks that decide whether the rollouts may be priced: the pinned case file, the rollouts' manifest and the
    served export. Returns the case file's digest, the manifest and a refusal message (``None`` when all hold).

    A production merge takes the expected train digest from ``--release-sums`` (the dataset release's SHA256SUMS) and
    requires the manifest of the rollouts (with its revision, export digest and rollout-content digest) and
    ``--export-dir``, whose digest it recomputes. The rollouts file is hashed and compared with the manifest.
    ``--allow-unverified`` is for the local smoke: a bare ``--cases-sha256`` and a missing manifest pass, but a
    manifest that exists is still checked."""
    expected = None
    if args.release_sums:
        expected = release_digest(args.release_sums)
        if args.cases_sha256 and args.cases_sha256.lower() != expected:
            return "", None, f"--cases-sha256 {args.cases_sha256} is not the release SHA256SUMS' {expected}"
    elif args.cases_sha256 and args.allow_unverified:
        expected = args.cases_sha256.lower()
    if expected is None:
        return "", None, "pass --release-sums <the release's SHA256SUMS> (smoke only: --cases-sha256 with --allow-unverified)"
    actual = file_sha256(args.cases)
    if actual != expected:
        what = "the release SHA256SUMS'" if args.release_sums else "the pinned"
        return actual, None, f"--cases hashes to {actual}, not {what} {expected}"
    manifest_path = Path(f"{args.rollouts}.manifest.json")
    manifest = None
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if "tool_schema_sha256" in manifest:
            return actual, None, "the rollouts were collected with the lookup tool turn; recollect them single-turn"
        if manifest.get("cases_sha256") != actual:
            return actual, None, f"the rollouts were collected from cases {manifest.get('cases_sha256')}, not {actual}"
    elif not args.allow_unverified:
        return actual, None, f"no rollout manifest at {manifest_path}: a production merge needs the collector's manifest"
    if not args.allow_unverified:
        if not str((manifest or {}).get("revision") or "").strip() or not (manifest or {}).get("export_digest"):
            return actual, None, "the rollout manifest records no revision or export digest (collect with --model-dir)"
        if not (manifest or {}).get("rollouts_sha256"):
            return actual, None, "the rollout manifest records no rollouts_sha256 (recollect or resume with this collector)"
        if not args.export_dir:
            return actual, None, "pass --export-dir, the served export, so its digest can be checked against the manifest"
    recorded = (manifest or {}).get("rollouts_sha256")
    if recorded:
        from collect_rollouts import rollouts_digest

        now = rollouts_digest(args.rollouts)
        if now != recorded:
            return actual, None, f"the rollouts file hashes to {now}, not the manifest's rollouts_sha256 {recorded}: edited after collection"
    if args.export_dir:
        from collect_rollouts import ManifestMismatch, check_export

        try:
            check_export((manifest or {}).get("export_digest"), args.export_dir)
        except ManifestMismatch as error:
            return actual, None, f"export: {error}"
    return actual, manifest, None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="write rollouts as unscored rows for score-offline-grpo")
    prepare.add_argument("--rollouts", required=True)
    prepare.add_argument("--out", required=True)

    combine = commands.add_parser("merge", help="publish a generation of arm_a.jsonl, arm_b.jsonl and report.json")
    combine.add_argument("--rollouts", required=True)
    combine.add_argument("--cases", required=True)
    combine.add_argument("--wc-scored", required=True, help="rows scored by score-offline-grpo")
    combine.add_argument(
        "--out-dir", required=True, help="the groups root: it holds generations/<id>/ and the CURRENT pointer, and nothing else"
    )
    combine.add_argument("--group-size", type=int, default=4)
    combine.add_argument("--tokenizer", help="HF model directory whose tokenizer and config measure Halo's rendered lengths")
    combine.add_argument("--max-prompt-tokens", type=int, help="drop groups whose prompt exceeds this cap")
    combine.add_argument("--max-completion-tokens", type=int, help="drop groups with a completion over this cap")
    combine.add_argument("--release-sums", help="the dataset release's SHA256SUMS (the Hub snapshot's own file, not one made from --cases)")
    combine.add_argument("--cases-sha256", help="sha256 of the train case file; with --release-sums it must agree")
    combine.add_argument("--export-dir", help="the served export: its digest must equal the rollout manifest's")
    combine.add_argument(
        "--case-ids", help="one case ID per line: only those groups are priced (the others are counted in report.not_selected)"
    )
    combine.add_argument(
        "--drop-equal-groups",
        action="store_true",
        help="drop groups whose rewards are equal in arm A and in arm B from both arms (equal_both); the Modal score step always passes it",
    )
    combine.add_argument(
        "--allow-unverified",
        action="store_true",
        help="smoke only: accept a bare --cases-sha256 and rollouts without a manifest",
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
    try:
        actual, manifest, refusal = _verify_inputs(args)
    except (ValueError, OSError) as error:
        actual, manifest, refusal = "", None, str(error)
    if refusal:
        print(f"build_groups.py merge: {refusal}", file=sys.stderr)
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
        drop_equal=args.drop_equal_groups,
        selected_ids=_read_ids(args.case_ids) if args.case_ids else None,
    )
    report["drop_equal_groups"] = args.drop_equal_groups
    report["cases_sha256"] = actual
    report["revision"] = (manifest or {}).get("revision")
    report["export_digest"] = (manifest or {}).get("export_digest")
    report["verified"] = not args.allow_unverified
    return publish_arms(Path(args.out_dir), arm_a, arm_b, report, group_size=args.group_size)


def _read_ids(path) -> set[str]:
    """A file of one ID per line, as ``--case-ids`` lists them (blank lines and surrounding whitespace ignored)."""
    return {line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()}


def _owned(root: Path) -> str | None:
    """Why ``root`` may not be published into: it holds files this tool did not write (``None`` when it may)."""
    if root.exists() and not root.is_dir():
        return f"{root} is a file"
    if root.is_dir() and any(root.iterdir()) and not (root / MARKER).exists():
        return f"{root} holds files this tool did not write (no {MARKER} marker); publish into a new directory"
    return None


def publish_arms(out_dir: Path, arm_a: list[dict], arm_b: list[dict], report: dict, *, group_size: int) -> int:
    """Publish a generation under ``out_dir``: ``generations/<id>/`` (immutable, content-addressed) holds both arm
    files and the report, and ``CURRENT`` names it. The generation is staged and moved in with one rename, the pointer
    is replaced atomically, so a reader sees the old pair or the new pair and a failed merge changes neither. Nothing
    but this tool's own tree is touched: a directory with other files in it is refused. With no kept group, ``out_dir``
    is left as it was and the report goes to ``report.failed.json`` beside it."""
    if report["kept"] == 0:
        failed = out_dir.parent / f"{out_dir.name}.report.failed.json"
        failed.parent.mkdir(parents=True, exist_ok=True)
        failed.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(
            f"build_groups.py merge: no groups kept (group_size={group_size}); wrote no arm files, report in {failed}",
            file=sys.stderr,
        )
        return 1
    refusal = _owned(out_dir)
    if refusal:
        print(f"build_groups.py merge: {refusal}", file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / MARKER).write_text("owned by build_groups.py: generations/<id>/ and CURRENT only\n", encoding="utf-8")
    pid = os.getpid()
    staging = out_dir / f".staging-{pid}"
    pointer_tmp = out_dir / f".{POINTER}.tmp-{pid}"
    shutil.rmtree(staging, ignore_errors=True)
    try:
        staging.mkdir()
        _write_jsonl(staging / "arm_a.jsonl", arm_a)
        _write_jsonl(staging / "arm_b.jsonl", arm_b)
        generation = _generation_id(staging / "arm_a.jsonl", staging / "arm_b.jsonl", report)
        report = {**report, "generation": generation}
        (staging / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        target = out_dir / GENERATIONS / generation
        target.parent.mkdir(exist_ok=True)
        if target.exists():  # the same id again: the generation is immutable, so keep it if its files are the staged ones
            differing = [name for name in ARM_FILES if file_sha256(staging / name) != _file_or_none(target / name)]
            if differing:
                print(
                    f"build_groups.py merge: generation {generation} already exists and {', '.join(differing)} differs "
                    f"from the staged content (edited after publication?); not reusing it",
                    file=sys.stderr,
                )
                shutil.rmtree(staging, ignore_errors=True)
                return 2
            shutil.rmtree(staging)
        else:
            staging.rename(target)
        files = {name: file_sha256(target / name) for name in ARM_FILES}
        pointer_tmp.write_text(json.dumps({"generation": generation, "files": files}, indent=2) + "\n", encoding="utf-8")
        os.replace(pointer_tmp, out_dir / POINTER)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        pointer_tmp.unlink(missing_ok=True)
        raise
    print(json.dumps(report))
    return 0


def resolve_generation(root) -> tuple[Path, str]:
    """The directory and id of the generation ``root/CURRENT`` names, after checking that its files are the ones
    published. A trainer calls this once and passes the directory on, so both arms read the same generation. A
    directory that already holds the arm files is taken as one generation: its name is the id, recomputed from
    the files (a changed or renamed directory is refused)."""
    root = Path(root)
    if (root / "arm_a.jsonl").exists():
        _check_content(root, root.name)
        return root, root.name
    pointer = json.loads((root / POINTER).read_text(encoding="utf-8"))
    generation = pointer["generation"]
    directory = root / GENERATIONS / generation
    for name, digest in pointer["files"].items():
        if file_sha256(directory / name) != digest:
            raise ValueError(f"{directory / name} changed after publication (generation {generation})")
    _check_content(directory, generation)
    return directory, generation


if __name__ == "__main__":
    raise SystemExit(main())
