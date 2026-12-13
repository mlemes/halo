# SPDX-License-Identifier: Apache-2.0
"""Compare pinned policy wording and evidence using offline train-only receipts."""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

from audited_calibration import MIN_PRECISION, MIN_RECALL, MIN_SUPPORT, _matrix
from audited_rl import BLOCK_SIZE, DEFAULT_POOL, MAX_BLOCKS, POOL_SHA256, TRAIN_SHA256, _parse_jsonl, _unique_object
from audited_score import DEFECTS, MISSING
from audited_score import _parse as parse_answer
from redesign_wc import (
    CONDITIONS,
    POLICIES,
    SELECTORS,
    digest,
    require_count,
    require_fields,
    require_text,
    require_utc,
    validate_identity,
    verify_receipt,
)

LANGUAGES = {"BR": "pt", "US": "en"}
COHORTS = ("planted", "natural")
VERDICTS = ("approvable", "insufficient_information", "not_approvable")
SEMANTIC = ("vague", "irrelevant", "redundant", "contradicted")
WORDING = ("old_original", "new_original")
EVIDENCE = ("new_original", "new_excerpt")
LONG_MESSAGE_BYTES = 32_000
INPUT_FIELDS = ("development", "confirmation", "identities", "budget", "selection_lock")
SCORE_POLICIES = (*POLICIES, "union")
TOTAL_FIELDS = (
    "packets",
    "events",
    "retries",
    "cost_microusd",
    "user_bytes",
    "assistant_bytes",
    "message_bytes",
    "attempted_message_bytes",
)


def _pool_ids() -> set[str]:
    data = DEFAULT_POOL.read_bytes()
    if sha256(data).hexdigest() != POOL_SHA256:
        raise ValueError("audited pool differs from the frozen pin")
    return {row["case_id"] for row in csv.DictReader(io.StringIO(data.decode()))}


def _validate_pool(ids):
    if not isinstance(ids, (list, set, tuple)) or len(ids) != MAX_BLOCKS * BLOCK_SIZE:
        raise ValueError("all 384 frozen pool IDs are required")
    clean = {require_text(value, "pool case ID") for value in ids}
    if len(clean) != len(ids):
        raise ValueError("duplicate pool case ID")
    return clean


def _training_index(rows, wanted):
    cases = {}
    seen = {}
    for row in rows:
        if not isinstance(row, dict) or row.get("split") != "train":
            raise ValueError("calibration accepts only train rows")
        key = require_text(row.get("id"), "training case ID")
        if key not in wanted:
            continue
        if key in seen:
            if row != seen[key]:
                raise ValueError(f"{key}: conflicting training rows")
            continue
        seen[key] = row
        country = row.get("country")
        messages = row.get("messages")
        if country not in LANGUAGES or not isinstance(messages, list) or len(messages) != 2:
            raise ValueError(f"{key}: expected a BR/US training user turn and reference")
        user, reference = messages
        for message, role in ((user, "user"), (reference, "assistant")):
            require_fields(message, ("role", "content"), f"{key} training message")
            if message["role"] != role:
                raise ValueError(f"{key}: training message roles differ")
            require_text(message["content"], f"{key} {role} text")
        gold = parse_answer(reference["content"])
        if gold is None:
            raise ValueError(f"{key}: reference is outside the audited finding schema")
        types = {finding["type"] for finding in gold["findings"]}
        cases[key] = (
            country,
            user["content"],
            gold["overall"],
            MISSING in types and bool(types.intersection(DEFECTS)),
        )
    missing = wanted - cases.keys()
    if missing:
        raise ValueError(f"missing {len(missing)} required training cases, including {min(missing)!r}")
    return cases


def _validate_identities(identities):
    require_fields(identities, CONDITIONS, "calibration identities")
    for condition, identity in identities.items():
        validate_identity(identity)
        if identity["condition"] != condition:
            raise ValueError("calibration deployment condition differs")
    original, excerpt = (identities[key] for key in EVIDENCE)
    changed = {key for key in original if original[key] != excerpt[key]}
    if changed != {"condition", "evidence_selector"}:
        raise ValueError("evidence pair must use the same policy IDs, wording and deployment")
    old = identities["old_original"]
    if (
        any(old[key] != original[key] for key in ("project", "region"))
        or old["environment"] == original["environment"]
        or old["condition_id"] == original["condition_id"]
        or set(old["policy_ids"].values()) & set(original["policy_ids"].values())
    ):
        raise ValueError("wording pair requires isolated old/new dry-run environments, conditions and policy IDs")


def label_digest(case_id: str, prompt: str, answer: str, kind: str, origin: str, observed_at: str) -> str:
    """Bind a blind independent label to its train case, answer and provenance."""
    return digest([case_id, digest(prompt), digest(answer), kind, origin, observed_at])


def _diagnoses(values, name, allowed=None):
    if not isinstance(values, list):
        raise ValueError(f"{name} must be a list")
    labels = [require_text(value, name) for value in values]
    if len(labels) != len(set(labels)) or (allowed is not None and set(labels) - set(allowed)):
        raise ValueError(f"{name} contains unknown or duplicate labels")
    return labels


def _validate_label(label, pin, excerpt):
    require_fields(
        label, ("reviewer", "blind", "status", "sample_sha256", "semantic", "literal", "omissions"), "label"
    )
    reviewer = require_text(label["reviewer"], "independent label reviewer")
    if label["status"] != "resolved" or label["blind"] is not True or label["sample_sha256"] != pin:
        raise ValueError("blinded independent label is unresolved or binds to a different sample")
    if (
        excerpt is not None
        and reviewer.strip().casefold() == require_text(excerpt.get("reviewer"), "excerpt reviewer").strip().casefold()
    ):
        raise ValueError("ground-truth and excerpt coverage reviews must be independent")
    semantic = _diagnoses(label["semantic"], "semantic diagnoses", SEMANTIC)
    return {
        "semantic": semantic,
        "literal": _diagnoses(label["literal"], "literal diagnoses"),
        "omissions": _diagnoses(label["omissions"], "omissions"),
    }


def _validate_samples(samples, phase):
    if not isinstance(samples, list):
        raise ValueError(f"{phase} requires a sample list")
    ids = set()
    for sample in samples:
        require_fields(
            sample,
            ("case_id", "kind", "origin", "observed_at", "answer", "label", "excerpt", "receipts"),
            f"{phase} sample",
        )
        key = require_text(sample["case_id"], "sample case ID")
        if key in ids:
            raise ValueError(f"{phase} repeats case ID {key!r}")
        ids.add(key)
    return ids


def _validate_holdout(cases, pool, development_ids, confirmation_ids):
    seen = {digest(cases[key][1]) for key in pool}
    excluded = set(pool)
    for phase, ids in (("development", development_ids), ("confirmation", confirmation_ids)):
        for key in sorted(ids):
            prompt_pin = digest(cases[key][1])
            if key in excluded or prompt_pin in seen:
                raise ValueError(f"{key}: {phase} overlaps another case by ID or exact prompt")
            seen.add(prompt_pin)
            excluded.add(key)


def _verify_selection(lock, development, confirmation, identities):
    require_fields(lock, ("condition", "identity_sha256", "development_sha256", "locked_at"), "selection lock")
    condition = lock["condition"]
    if condition not in EVIDENCE or lock["identity_sha256"] != digest(identities[condition]):
        raise ValueError("selection lock differs from the chosen evidence selector or policy identity")
    if lock["development_sha256"] != digest(development):
        raise ValueError("selection lock differs from the development receipts and labels")
    locked = require_utc(lock["locked_at"])
    if any(require_utc(row["observed_at"]) >= locked for row in development):
        raise ValueError("development observations must predate the selection lock")
    if any(require_utc(row["observed_at"]) <= locked for row in confirmation):
        raise ValueError("fresh confirmation observations must follow the selection lock")
    return condition, locked


def _read_samples(samples, phase, cases, identities, conditions, seen_events, locked):
    examples = []
    for row in samples:
        case_id = row["case_id"]
        country, prompt, verdict, mixed = cases[case_id]
        try:
            origin = require_text(row["origin"], "sample provenance")
            answer = require_text(row["answer"], "calibration answer")
            kind = row["kind"]
            if kind not in COHORTS:
                raise ValueError("answer kind must be planted or natural")
            pin = label_digest(case_id, prompt, answer, kind, origin, row["observed_at"])
            needs_excerpt = "new_excerpt" in conditions
            if needs_excerpt and not isinstance(row["excerpt"], dict):
                raise ValueError("missing independent excerpt coverage review")
            if not needs_excerpt and row["excerpt"] is not None:
                raise ValueError("original-only confirmation requires a null excerpt")
            diagnoses = _validate_label(row["label"], pin, row["excerpt"])
            require_fields(row["receipts"], conditions, "paired receipts")
            flags, usage, message_pins = {}, {}, {}
            observed_at = require_utc(row["observed_at"])
            for condition in conditions:
                verified = verify_receipt(
                    prompt,
                    answer,
                    row["receipts"][condition],
                    identities[condition],
                    excerpt=row["excerpt"] if condition == "new_excerpt" else None,
                )
                if verified is None:
                    raise ValueError("missing policy receipt for a nonblank calibration answer")
                if verified.first_sent_at < observed_at or (
                    phase == "development" and verified.last_sent_at >= locked
                ):
                    raise ValueError("scoring attempts fall outside the sample's observation and selection window")
                if any(event_id in seen_events for event_id in verified.event_ids):
                    raise ValueError("scoring event reused across calibration conditions or samples")
                seen_events.update(verified.event_ids)
                flags[condition] = verified.flags
                message_pins[condition] = verified.messages_sha256
                usage[condition] = {
                    "packets": len(verified.messages_sha256),
                    **{field: getattr(verified, field) for field in TOTAL_FIELDS[1:]},
                }
            if phase == "development" and message_pins["old_original"] != message_pins["new_original"]:
                raise ValueError("wording pair differs in exact messages")
        except ValueError as error:
            raise ValueError(f"{phase} {case_id}: {error}") from error
        expected = {
            "unhelpful": bool(set(diagnoses["semantic"]) & {"vague", "irrelevant", "redundant"}),
            "contradicted": "contradicted" in diagnoses["semantic"],
        }
        examples.append(
            {
                "full_source": needs_excerpt and row["excerpt"].get("mode") == "full_source",
                "case_id": case_id,
                "sample_sha256": pin,
                "phase": phase,
                "kind": kind,
                "origin": origin,
                "observed_at": row["observed_at"],
                "prompt_sha256": digest(prompt),
                "answer_sha256": digest(answer),
                "country": country,
                "language": LANGUAGES[country],
                "verdict": verdict,
                "mixed": mixed,
                "prompt_bytes": len(prompt.encode()),
                "answer_bytes": len(answer.encode()),
                "diagnoses": diagnoses,
                "expected": expected,
                "flags": flags,
                "usage": usage,
                "messages_sha256": message_pins,
                "evidence_selectors": {condition: SELECTORS[condition] for condition in conditions},
            }
        )
    return examples


def _flag(flags, policy):
    if policy == "union":
        return any(flags.values())
    if "unsupported" in flags:
        return flags["unsupported"] if policy == "contradicted" else flags["vague"] or flags["irrelevant"]
    return flags[policy]


def _paired(examples, first, second):
    results = {}
    for policy in SCORE_POLICIES:
        transitions = Counter()
        for example in examples:
            old, new = (_flag(example["flags"][condition], policy) for condition in (first, second))
            truth = _flag(example["expected"], policy)
            transitions[(old == truth, new == truth)] += 1
        results[policy] = {
            "both_correct": transitions[(True, True)],
            "only_first_correct": transitions[(True, False)],
            "only_second_correct": transitions[(False, True)],
            "both_wrong": transitions[(False, False)],
        }
    return results


def _coverage(examples):
    coverage = {}
    for country, language in LANGUAGES.items():
        subset = [example for example in examples if example["country"] == country]
        verdicts = {verdict: sum(row["verdict"] == verdict for row in subset) for verdict in VERDICTS}
        mixed = sum(row["mixed"] for row in subset)
        natural_passes = sum(row["kind"] == "natural" and not any(row["expected"].values()) for row in subset)
        coverage[language] = {
            "verdicts": verdicts,
            "mixed": mixed,
            "natural_passes": natural_passes,
            "cases": len(subset),
        }
    return coverage


def _metrics(examples, conditions):
    return {
        condition: {
            policy: _matrix(
                [(_flag(row["expected"], policy), _flag(row["flags"][condition], policy)) for row in examples]
            )
            for policy in SCORE_POLICIES
        }
        for condition in conditions
    }


def _passes(matrix):
    return (
        matrix["tp"] + matrix["fn"] >= MIN_SUPPORT
        and matrix["tn"] + matrix["fp"] >= MIN_SUPPORT
        and (matrix["precision"] or 0) >= MIN_PRECISION
        and (matrix["recall"] or 0) >= MIN_RECALL
    )


def _results(examples, conditions):
    result = {}
    reference = "new_original" if "new_original" in conditions else conditions[0]
    for language in LANGUAGES.values():
        result[language] = {}
        for kind in COHORTS:
            subset = [row for row in examples if row["language"] == language and row["kind"] == kind]
            sizes = {"short": [], "long": []}
            for row in subset:
                size = "long" if row["usage"][reference]["message_bytes"] >= LONG_MESSAGE_BYTES else "short"
                sizes[size].append(row)
            result[language][kind] = {
                "answers": len(subset),
                "full_source_answers": sum(row["full_source"] for row in subset),
                "cases": len({row["case_id"] for row in subset}),
                "diagnoses": {
                    field: dict(Counter(item for row in subset for item in row["diagnoses"][field]))
                    for field in ("semantic", "literal", "omissions")
                },
                "metrics": _metrics(subset, conditions),
                "wording_pair": _paired(subset, *WORDING) if "old_original" in conditions else None,
                "evidence_pair": _paired(subset, *EVIDENCE) if set(EVIDENCE) <= set(conditions) else None,
                "usage": _usage(subset, conditions),
                "by_serialized_size": {
                    size: {
                        "answers": len(rows),
                        "metrics": _metrics(rows, conditions),
                        "usage": _usage(rows, conditions),
                    }
                    for size, rows in sizes.items()
                },
            }
    return result


def _usage(examples, conditions):
    totals = {}
    for condition in conditions:
        totals[condition] = {
            field: sum(row["usage"][condition][field] for row in examples if condition in row["usage"])
            for field in TOTAL_FIELDS
        }
    return totals


def report(
    train_cases, development, confirmation, identities, *, budget, selection_lock, synthetic_pool_ids=None
) -> dict:
    """Verify paired development and fresh, selected-condition confirmation receipts.

    Observation times and the selection lock require independent records. Local checks bind the supplied
    lock to the development records and selected identity. Synthetic pool IDs are fixture-only.
    """
    pool = _validate_pool(_pool_ids() if synthetic_pool_ids is None else synthetic_pool_ids)
    development_ids = _validate_samples(development, "development")
    confirmation_ids = _validate_samples(confirmation, "confirmation")
    cases = _training_index(train_cases, pool | development_ids | confirmation_ids)
    _validate_holdout(cases, pool, development_ids, confirmation_ids)
    require_fields(budget, ("events", "cost_microusd"), "calibration budget")
    for field, value in budget.items():
        require_count(value, f"budget {field}")
    _validate_identities(identities)
    condition, locked = _verify_selection(selection_lock, development, confirmation, identities)
    seen_events = set()
    dev = _read_samples(development, "development", cases, identities, CONDITIONS, seen_events, locked)
    dev_coverage = _coverage(dev)
    if any(not language["cases"] for language in dev_coverage.values()):
        raise ValueError("development requires both languages")
    fresh = _read_samples(confirmation, "confirmation", cases, identities, (condition,), seen_events, locked)
    results = _results(fresh, (condition,))
    natural_matrices = [
        matrix for language in results.values() for matrix in language["natural"]["metrics"][condition].values()
    ]
    for matrix in natural_matrices:
        matrix["passed"] = _passes(matrix)
    coverage = _coverage([row for row in fresh if row["kind"] == "natural"])
    for section in coverage.values():
        section["passed"] = (
            all(section["verdicts"].values()) and section["mixed"] > 0 and section["natural_passes"] > 0
        )
    condition_passed = all(matrix["passed"] for matrix in natural_matrices) and all(
        section["passed"] for section in coverage.values()
    )
    usage = _usage(dev + fresh, CONDITIONS)
    spent = {field: sum(condition[field] for condition in usage.values()) for field in budget}
    within_budget = all(spent[field] <= budget[field] for field in budget)
    return {
        "passed": within_budget and condition_passed,
        "synthetic": synthetic_pool_ids is not None,
        "thresholds": {
            "positives": MIN_SUPPORT,
            "negatives": MIN_SUPPORT,
            "precision": MIN_PRECISION,
            "recall": MIN_RECALL,
            "confidence": 0.95,
        },
        "condition": condition,
        "condition_passed": {condition: condition_passed},
        "identity": identities[condition],
        "identities": identities,
        "selection_lock": selection_lock,
        "event_ids": sorted(seen_events),
        "coverage": coverage,
        "development_coverage": dev_coverage,
        "long_message_bytes": LONG_MESSAGE_BYTES,
        "budget": {"limits": budget, "spent": spent, "passed": within_budget},
        "usage": usage,
        "development": _results(dev, CONDITIONS),
        "confirmation": results,
        "samples": dev + fresh,
    }


def _load_report(train_path, input_path, expected_sha, *, synthetic=False):
    raw = Path(input_path).read_bytes()
    actual_sha = sha256(raw).hexdigest()
    if (not synthetic or expected_sha is not None) and actual_sha != expected_sha:
        raise ValueError("calibration input SHA-256 differs from the independent pin")
    inputs = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
    fields = (*INPUT_FIELDS, "synthetic_pool_ids") if synthetic else INPUT_FIELDS
    require_fields(inputs, fields, "calibration input")
    pool = _validate_pool(inputs["synthetic_pool_ids"] if synthetic else _pool_ids())
    wanted = pool | _validate_samples(inputs["development"], "development")
    wanted |= _validate_samples(inputs["confirmation"], "confirmation")
    training, train_pin = _parse_jsonl(train_path, wanted=None if synthetic else wanted)
    if not synthetic and train_pin != TRAIN_SHA256:
        raise ValueError("train JSONL differs from the frozen train pin")
    return {**report(training, **inputs), "train_sha256": train_pin, "input_sha256": actual_sha}


def load_calibration(train_path, input_path, expected_sha) -> dict:
    """Verify the exact production CLI inputs and require passing fresh confirmation."""
    result = _load_report(train_path, input_path, expected_sha)
    if not result["passed"]:
        raise ValueError("calibration failed the natural confirmation or budget gate")
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path, help="frozen train JSONL, or explicit synthetic fixtures")
    parser.add_argument(
        "--input", required=True, type=Path, help="identities, development, confirmation, lock and budget JSON"
    )
    parser.add_argument("--expected-sha", help="independent SHA-256 of the exact production input JSON")
    parser.add_argument("--synthetic", action="store_true", help="require synthetic_pool_ids in the input JSON")
    args = parser.parse_args(argv)
    try:
        output = _load_report(args.train, args.input, args.expected_sha, synthetic=args.synthetic)
    except (OSError, ValueError, RecursionError) as error:
        print(error, file=sys.stderr)  # noqa: T201
        return 2
    print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))  # noqa: T201
    return 0 if output["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
