# SPDX-License-Identifier: Apache-2.0
"""White Circle scoring cache: score each completion once, retry only what is unresolved.

Halo's scorer opens its output with "w", so a retry over the same output file would rescore everything and
overwrite earlier rows, and it drops a completion it could not score (the row comes back with fewer completions
and rewards). The cache therefore works per completion: a key is the prompt hash, the final answer's hash and the
policy config text, so a changed policy set never reuses an old score, rows scored in several partial attempts
combine, and a retry feeds the scorer only the completions still unpriced. Any per-completion list the scorer
writes beside ``rewards`` is kept next to the reward.
"""

import hashlib
import json
import math
from pathlib import Path

import yaml

import _paths  # noqa: F401
from transcripts import final_text

CACHE_FORMAT = 2  # 1 was the round-2 ``{key, row}`` lines; 2 is ``{v, key, reward, extra}``
PLACEHOLDER_MARKERS = ("PLACEHOLDER", "POLICY_ID_", "ENVIRONMENT_ID")
_ROW_FIELDS = frozenset({"prompt", "completions", "rewards", "case_id"})


def config_hash(config_text: str) -> str:
    return hashlib.sha256(config_text.encode("utf-8")).hexdigest()


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def completion_key(prompt, completion, config_text: str) -> str:
    return f"{_digest(prompt)[:32]}:{_digest(final_text(completion))[:32]}:{config_hash(config_text)[:16]}"


def _valid(reward) -> bool:
    return isinstance(reward, (int, float)) and not isinstance(reward, bool) and math.isfinite(reward) and -1.0 <= reward <= 1.0


def load_cache(path) -> dict[str, dict]:
    """Cache entries by key: ``{"reward": float, "extra": {...}}``."""
    path = Path(path)
    cache: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entry = json.loads(line)
                if "row" in entry or "reward" not in entry:
                    raise SystemExit(
                        f"{path}: an older cache format (lines with a `row`, not a `reward`); its scores cannot be "
                        f"migrated, so move the file aside and rerun the score step to price those completions again"
                    )
                if entry.get("v", CACHE_FORMAT) != CACHE_FORMAT:
                    raise SystemExit(f"{path}: cache format version {entry['v']}, this code reads {CACHE_FORMAT}")
                cache[entry["key"]] = {"reward": entry["reward"], "extra": entry.get("extra") or {}}
    return cache


def split_unresolved(rows: list[dict], cache: dict[str, dict], config_text: str) -> list[dict]:
    """The rows the scorer still has to price, each cut to its unpriced completions (a copy, order kept, a
    repeated answer sent once)."""
    todo = []
    for row in rows:
        seen: set[str] = set()
        missing = []
        for completion in row.get("completions") or []:
            key = completion_key(row.get("prompt"), completion, config_text)
            if key not in cache and key not in seen:
                seen.add(key)
                missing.append(completion)
        if missing:
            todo.append({**row, "completions": missing})
    return todo


def absorb(path, scored_rows: list[dict], cache: dict[str, dict], config_text: str) -> int:
    """Append every priced completion of ``scored_rows`` to the cache file and dict; return how many were new.

    A scored row may carry fewer completions than were sent (the scorer dropped some); each remaining
    completion keeps its own reward. A row whose ``rewards`` do not line up with its completions is skipped."""
    added = 0
    with Path(path).open("a", encoding="utf-8") as handle:
        for row in scored_rows:
            completions, rewards = row.get("completions") or [], row.get("rewards")
            if not isinstance(rewards, list) or len(rewards) != len(completions):
                continue
            lists = {
                name: value
                for name, value in row.items()
                if name not in _ROW_FIELDS and isinstance(value, list) and len(value) == len(completions)
            }
            for index, (completion, reward) in enumerate(zip(completions, rewards, strict=True)):
                key = completion_key(row.get("prompt"), completion, config_text)
                if key in cache or not _valid(reward):
                    continue
                entry = {"reward": reward, "extra": {name: value[index] for name, value in lists.items()}}
                cache[key] = entry
                handle.write(json.dumps({"v": CACHE_FORMAT, "key": key, **entry}, ensure_ascii=False) + "\n")
                added += 1
    return added


def assemble(rows: list[dict], cache: dict[str, dict], config_text: str) -> list[dict]:
    """Rows in input order with the full completion list and its rewards; a row with any completion still
    unpriced is left out (merge then drops it as missing_wc or incomplete_wc). Every per-completion list the scorer
    wrote beside ``rewards`` and that all the row's completions have is emitted aligned with the completions."""
    out = []
    for row in rows:
        completions = row.get("completions") or []
        entries = [cache.get(completion_key(row.get("prompt"), completion, config_text)) for completion in completions]
        if completions and all(entries):
            names = set.intersection(*(set(entry["extra"]) for entry in entries))
            aligned = {name: [entry["extra"][name] for entry in entries] for name in sorted(names)}
            out.append({**row, **aligned, "rewards": [entry["reward"] for entry in entries]})
    return out


def unpriced_completions(rows: list[dict], cache: dict[str, dict], config_text: str) -> int:
    return sum(len(row["completions"]) for row in split_unresolved(rows, cache, config_text))


def _walk(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from _walk(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _walk(item)
    else:
        yield value


def check_policy_config(config_text: str, expected_policies: int | None = None, active_policies: int | None = None) -> None:
    """Refuse a score_wc.yaml whose id fields still carry placeholders, or that lists a different number of policies.

    The YAML is parsed: only ``environment_id`` and the ``policies`` ids are checked, so a placeholder named in a
    comment does not reject a filled file. ``active_policies`` is the operator's count of policies active in the
    White Circle environment: the scorer applies no policy filter, so the file's list does not decide which
    policies run, and a count that differs from ``expected_policies`` is refused."""
    spec = yaml.safe_load(config_text)
    terms = spec.get("rewards") if isinstance(spec, dict) else None
    if not isinstance(terms, list) or not terms:
        raise SystemExit("score_wc.yaml has no `rewards` list")
    for term in terms:
        if not isinstance(term, dict):
            raise SystemExit("score_wc.yaml: every `rewards` entry must be a mapping")
        ids = [term.get("environment_id"), *_walk(term.get("policies") or [])]
        for value in ids:
            if not isinstance(value, str) or not value.strip():
                raise SystemExit("score_wc.yaml: environment_id and every policy id must be a non-empty string")
            for marker in PLACEHOLDER_MARKERS:
                if marker in value:
                    raise SystemExit(f"score_wc.yaml still holds a placeholder ({marker}); fill the printed policy ids first")
    if expected_policies is not None:
        listed = sum(len(term.get("policies") or []) for term in terms)
        if listed != expected_policies:
            raise SystemExit(f"score_wc.yaml lists {listed} policies, expected {expected_policies}")
        if active_policies != expected_policies:
            raise SystemExit(
                f"{active_policies} policies are confirmed active in the White Circle environment, expected "
                f"{expected_policies}: the scorer sends every active policy whatever this file lists, so "
                f"deactivate the others (or set --policies to the active count) and pass --active-policies"
            )


def check_policy_configs(config_texts: list[str], expected_policies: int, active_policies: int | None) -> None:
    """Refuse a per-policy config set that cannot be scored one policy per call.

    Each text must pass :func:`check_policy_config` and list exactly one policy; the ids may not repeat across the
    texts; their total must be ``expected_policies``; and the operator's ``active_policies`` count must match it."""
    listed: list[str] = []
    for config_text in config_texts:
        check_policy_config(config_text)
        spec = yaml.safe_load(config_text)
        terms = spec["rewards"]
        policies = [policy for term in terms for policy in (term.get("policies") or [])]
        if len(policies) != 1:
            raise SystemExit(
                f"each per-policy config must list exactly one policy, got {len(policies)}: "
                "one file holds one policy so one scorer call prices one view"
            )
        listed.extend(policies)
    if len(listed) != len(set(listed)):
        raise SystemExit(f"policy ids repeat across the per-policy configs: {listed}")
    if len(listed) != expected_policies:
        raise SystemExit(f"the per-policy configs list {len(listed)} policies, expected {expected_policies}")
    if active_policies != expected_policies:
        raise SystemExit(
            f"{active_policies} policies are confirmed active in the White Circle environment, expected "
            f"{expected_policies}: deactivate the others (or set --policies to the active count) and pass "
            f"--active-policies"
        )


def combine(rows: list[dict], per_policy: dict[str, list[dict]]) -> list[dict]:
    """Original rows with the mean of every policy's rewards and each policy's own rewards beside it.

    ``per_policy`` maps a policy name to that policy's assembled view rows (``assemble`` over ``view_rows`` output).
    A row is emitted only when every policy has it and its rewards line up with the original completions."""
    if not per_policy:
        raise ValueError("per_policy is empty")
    indexed = {name: {row.get("row_index"): row for row in policy_rows} for name, policy_rows in per_policy.items()}
    combined = []
    for index, row in enumerate(rows):
        completions = row["completions"]
        entries = []
        for name, by_index in indexed.items():
            entry = by_index.get(index)
            rewards = entry.get("rewards") if entry is not None else None
            if not isinstance(rewards, list) or len(rewards) != len(completions):
                break
            entries.append((name, rewards))
        else:
            combined.append(
                {
                    "case_id": row.get("case_id"),
                    "prompt": row["prompt"],
                    "completions": completions,
                    "rewards": [sum(values) / len(values) for values in zip(*(rewards for _, rewards in entries))],
                    **{f"wc_{name}": rewards for name, rewards in entries},
                }
            )
    return combined
