"""Check audited rollouts locally or produce White Circle flags with explicit --score."""

from __future__ import annotations

# Import Halo and its accelerator stack only in the commands that need it.
# ruff: noqa: PLC0415
import argparse
import asyncio
import hashlib
import json
import math
import re
from pathlib import Path

from audited_rl import POLICIES, _parse_jsonl, _prompts, _validate_rollout, _write_jsonl, load_pool
from citations import valid_provision_id
from wc_views import MAX_MESSAGE_BYTES, split_text

SPEC = Path(__file__).parent / "config" / "audited_policies.json"
RULE = re.compile(r"^\[([a-zA-Z0-9][a-zA-Z0-9.\-]*)\]", re.MULTILINE)
CONTEXT = re.compile(r"^\[(?:REGULATORY CONTEXT|CONTEXTO REGULATÓRIO)\]$", re.MULTILINE)
DOCUMENT = re.compile(r"^\[DOCUMENTO?\]$", re.MULTILINE)


def digest(value) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def normalized_id(value):
    value = value.strip()
    return value[1:-1].strip() if value.startswith("[") and value.endswith("]") else value


def rules_in(context):
    markers = list(RULE.finditer(context))
    return {
        m[1]: context[m.end() : markers[i + 1].start() if i + 1 < len(markers) else None]
        for i, m in enumerate(markers)
    }


def packets(prompt: str, answer: str) -> list[str]:
    """Return consecutive user messages in ONE scoring sample. Preserve all filing text.

    Filing IDs are often aliases, so cutting the document by those IDs loses evidence.
    Remove uncited provisions in large contexts, preserving all versions of cited rules.
    """
    if not answer.strip():
        return []
    if len(answer.encode()) >= MAX_MESSAGE_BYTES:
        raise ValueError("assistant message too large")
    if len(prompt.encode()) < 32_000:
        return [prompt]
    header = CONTEXT.search(prompt)
    doc = DOCUMENT.search(prompt)
    if header is None or doc is None or doc.start() <= header.end():
        raise ValueError("cannot separate regulatory context and filing")
    context = prompt[header.end() : doc.start()]
    markers = list(RULE.finditer(context))
    findings = None
    try:
        findings = json.loads(answer)["findings"]
        cited = {normalized_id(pid) for f in findings for pid in f["provision_ids"] if isinstance(pid, str)}
    except (KeyError, TypeError, ValueError, RecursionError):
        cited = set()
    internal_only = isinstance(findings, list) and all(
        isinstance(f, dict) and f.get("type") == "internal_inconsistency" and f.get("provision_ids") == []
        for f in findings
    )
    if markers and (cited or internal_only):
        supplied = rules_in(context)
        parents = set()
        missing = []
        for pid in cited:
            if not valid_provision_id(pid, supplied):
                missing.append(pid)
                continue
            parents.add(max((key for key in supplied if pid == key or pid.startswith(key + "-")), key=len))
        pieces = [context[: markers[0].start()]]
        for i, match in enumerate(markers):
            end = markers[i + 1].start() if i + 1 < len(markers) else len(context)
            section = context[match.start() : end]
            if match[1] in parents:
                pieces.append(section)
            else:
                headings = re.search(r"^#", section, re.MULTILINE)
                if headings:
                    pieces.append(section[headings.start() :])
        absent = sorted(missing)
        if absent:
            pieces.append("\nUnresolved provision IDs: " + json.dumps(absent, ensure_ascii=False) + "\n")
        prompt = prompt[: header.end()] + "".join(pieces) + prompt[doc.start() :]
    return split_text(prompt, MAX_MESSAGE_BYTES - 1)


def evidence_packets(prompt, answer):
    """Independently check each cited rule set. Never separate the two sides of an internal conflict."""
    if not answer.strip():
        return []
    if len(answer.encode()) >= MAX_MESSAGE_BYTES:
        raise ValueError("assistant message too large")
    try:
        findings = json.loads(answer)["findings"]
    except (KeyError, TypeError, ValueError, RecursionError):
        findings = None
    if not isinstance(findings, list) or len(findings) < 2 or len(prompt.encode()) < 32000:
        return [packets(prompt, answer)]
    if len(findings) > 32:
        return [packets(prompt, answer)]
    unique = {}
    for finding in findings:
        excerpt = packets(prompt, json.dumps({"findings": [finding]}, ensure_ascii=False))
        key = digest(excerpt)
        unique.setdefault(key, (excerpt, []))[1].append(finding)
    if len(unique) == 1:
        return [next(iter(unique.values()))[0]]
    # Each independent check gets the whole answer and only its assigned findings to judge.
    result = []
    for excerpt, subset in unique.values():
        targets = [i + 1 for i, f in enumerate(findings) if f in subset]
        instruction = "Only assess findings at these 1-based positions for this evidence packet: " + json.dumps(
            targets
        )
        result.append([*excerpt, instruction])
    return result


def combined(flags):
    return {name: any(row[name] for row in flags) for name in POLICIES} if flags else None


def read_flags(result, keys) -> dict[str, bool]:
    """Require all three independent measurements and the matching aggregate."""
    if result.error or result.score is None or len(keys) != 4:
        raise ValueError("unscored White Circle answer")
    values = [result.metrics.get(k) for k in keys]
    if any(v not in (0, 1) for v in values) or values[0] != any(values[1:]):
        raise ValueError("missing or inconsistent policy metrics")
    if not math.isclose(result.score, 1 - sum(values[1:]) / 3, abs_tol=1e-8):
        raise ValueError("inconsistent policy fraction")
    return dict(zip(POLICIES, map(bool, values[1:]), strict=True))


def cached_flags(receipt, key, keys):
    from halo.rewards.scorers.base import ScoreResult

    records, _ = _parse_jsonl(receipt)
    (data,) = records
    if data["key"] != key:
        raise ValueError("wrong cached input")
    return read_flags(ScoreResult(data["score"], data["metrics"]), keys)


def validate_identity(identity):
    if (
        not identity["project"]
        or not identity["environment"]
        or identity["region"] not in ("us", "eu")
        or not re.fullmatch("[0-9a-f]{64}", identity["calibration_sha256"])
        or identity["spec_sha256"] != hashlib.sha256(SPEC.read_bytes()).hexdigest()
        or set(identity["policies"]) != set(POLICIES)
        or len(set(identity["policies"].values())) != 3
    ):
        raise ValueError("unverified deployment or calibration pin")


def verify_receipts(path, rollouts, rows):
    from halo.rewards.terms import View, WhiteCircleTerm, metric_key

    cache = Path(str(path) + ".receipts")
    records, _ = _parse_jsonl(cache / "identity.json")
    (identity,) = records
    validate_identity(identity)
    ids = tuple(identity["policies"][p] for p in POLICIES)
    term = WhiteCircleTerm(
        environment_id=identity["environment"],
        region=identity["region"],
        policies=ids,
        view=View.FULL,
        name="audited_review",
    )
    keys = tuple(metric_key(term, p) for p in ("flagged", *ids))
    for rollout, row in zip(rollouts, rows, strict=True):
        for answer, stored in zip(rollout["completions"], row["flags"], strict=True):
            flags = []
            for messages in evidence_packets(rollout["prompt"][0]["content"], answer):
                key = digest([identity, messages, answer])
                flags.append(cached_flags(cache / (key + ".json"), key, keys))
            if combined(flags) != stored:
                raise ValueError("policy decisions differ from raw receipts")
    return identity


async def score_answer(scorer, sample_type, prompts, answer, cache, identity):
    key = digest([identity, prompts, answer])
    receipt = cache / (key + ".json")
    if receipt.exists():
        return cached_flags(receipt, key, scorer.metric_keys)
    sample = sample_type(
        prompt=[{"role": "user", "content": s} for s in prompts],
        completion=[{"role": "assistant", "content": answer}],
        final_answer=answer,
    )
    result = await scorer.score_one(sample)
    flags = read_flags(result, scorer.metric_keys)
    record = {"key": key, "score": result.score, "metrics": result.metrics}
    _write_jsonl(receipt, [record])
    return flags


async def score(rows, args):
    from halo.rewards.samples import ScoringSample
    from halo.rewards.scorers.whitecircle import WhiteCircleScorer
    from halo.rewards.terms import View, WhiteCircleTerm

    policy_ids = tuple(args.policy_ids)
    if not all(policy_ids) or len(set(policy_ids)) != 3:
        raise ValueError("three distinct policy IDs required in draft order")
    term = WhiteCircleTerm(
        region=args.region, environment_id=args.environment, policies=policy_ids, view=View.FULL, name="audited_review"
    )
    identity = {
        "environment": args.environment,
        "project": args.project,
        "region": args.region,
        "policies": dict(zip(POLICIES, policy_ids, strict=True)),
        "calibration_sha256": args.calibration_sha256,
        "spec_sha256": hashlib.sha256(SPEC.read_bytes()).hexdigest(),
    }
    validate_identity(identity)
    cache = args.output.parent / (args.output.name + ".receipts")
    cache.mkdir(exist_ok=True, parents=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    pin = cache / "identity.json"
    if pin.exists():
        if _parse_jsonl(pin)[0] != [identity]:
            raise ValueError("deployment changed during scoring")
    else:
        _write_jsonl(pin, [identity])
    scorer = WhiteCircleScorer(term)
    output = []
    try:
        await scorer.verify()
        for row in rows:
            flags = []
            for answer in row["completions"]:
                results = [
                    await score_answer(scorer, ScoringSample, messages, answer, cache, identity)
                    for messages in evidence_packets(row["prompt"][0]["content"], answer)
                ]
                flags.append(combined(results))
            output.append({"case_id": row["case_id"], "digest": digest(row), "flags": flags})
    finally:
        await scorer.aclose()
    _write_jsonl(args.output, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--blocks", type=int, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--score", action="store_true", help="Send to the live service. Consumes sponsor credits.")
    parser.add_argument("--environment")
    parser.add_argument("--project")
    parser.add_argument("--region", choices=("us", "eu"), default="us")
    parser.add_argument("--calibration-sha256")
    parser.add_argument("--policy-ids", nargs=3, metavar=("VAGUE", "IRRELEVANT", "UNSUPPORTED"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cases = load_pool(args.train, SPEC.with_name("audited-pool.csv"), args.blocks)
    rows, sha = _parse_jsonl(args.rollouts)
    (manifest,) = _parse_jsonl(Path(str(args.rollouts) + ".manifest.json"))[0]
    if manifest["rollouts_sha256"] != sha or manifest["revision"] != args.revision:
        raise ValueError("unverified rollout manifest")
    active = 0
    for expected, row in zip(_prompts(cases), rows, strict=True):
        for answer in _validate_rollout(row, expected, manifest["model"], args.revision):
            active += bool(evidence_packets(row["prompt"][0]["content"], answer))
    if args.score:
        if not (args.environment and args.policy_ids and args.output and args.project and args.calibration_sha256):
            parser.error("--score requires --project, --environment, --calibration-sha256, --policy-ids and --output")
        asyncio.run(score(rows, args))
    return {"groups": len(rows), "nonempty": active, "live_scoring": args.score}


if __name__ == "__main__":
    print(json.dumps(main()))  # noqa: T201
