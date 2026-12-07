# SPDX-License-Identifier: Apache-2.0
"""White Circle scoring cache: score each history once, retry only what is unresolved.

Halo's scorer opens its output with "w", so a retry over the same output file would rescore everything and
overwrite earlier rows. The score step instead feeds the scorer only the rows with no cached score, then
folds the fresh rows into this cache. A key is the transcript hash plus the policy config text, so a changed
policy set never reuses an old score.
"""

import hashlib
import json
import math
from pathlib import Path

import _paths  # noqa: F401
from transcripts import transcript_hash

PLACEHOLDER_MARKERS = ("PLACEHOLDER", "POLICY_ID_", "ENVIRONMENT_ID")


def config_hash(config_text: str) -> str:
    return hashlib.sha256(config_text.encode("utf-8")).hexdigest()


def row_key(row: dict, config_text: str) -> str:
    return f"{transcript_hash(row.get('prompt'), row.get('completions'))}:{config_hash(config_text)[:16]}"


def _resolved(row: dict) -> bool:
    rewards = row.get("rewards")
    if not isinstance(rewards, list) or len(rewards) != len(row.get("completions") or []) or not rewards:
        return False
    return all(
        isinstance(r, (int, float)) and not isinstance(r, bool) and math.isfinite(r) and 0.0 <= r <= 1.0
        for r in rewards
    )


def load_cache(path) -> dict[str, dict]:
    path = Path(path)
    cache: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entry = json.loads(line)
                cache[entry["key"]] = entry["row"]
    return cache


def split_unresolved(rows: list[dict], cache: dict[str, dict], config_text: str) -> list[dict]:
    """The rows the scorer still has to price."""
    return [row for row in rows if row_key(row, config_text) not in cache]


def absorb(path, scored_rows: list[dict], cache: dict[str, dict], config_text: str) -> int:
    """Append every fully resolved scored row to the cache file and dict; return how many were new."""
    added = 0
    with Path(path).open("a", encoding="utf-8") as handle:
        for row in scored_rows:
            key = row_key(row, config_text)
            if key in cache or not _resolved(row):
                continue
            cache[key] = row
            handle.write(json.dumps({"key": key, "row": row}, ensure_ascii=False) + "\n")
            added += 1
    return added


def assemble(rows: list[dict], cache: dict[str, dict], config_text: str) -> list[dict]:
    """Scored rows in input order; a row still unresolved is left out (merge then drops it as missing_wc)."""
    return [cache[key] for key in (row_key(row, config_text) for row in rows) if key in cache]


def check_policy_config(config_text: str, expected_policies: int | None = None) -> None:
    """Refuse a score_wc.yaml that still carries placeholder IDs, or lists a different number of policies."""
    for marker in PLACEHOLDER_MARKERS:
        if marker in config_text:
            raise SystemExit(f"score_wc.yaml still holds a placeholder ({marker}); fill the printed policy ids first")
    if expected_policies is not None:
        import yaml

        spec = yaml.safe_load(config_text)
        listed = sum(len(term.get("policies") or []) for term in spec.get("rewards") or [])
        if listed != expected_policies:
            raise SystemExit(f"score_wc.yaml lists {listed} policies, expected {expected_policies}")
