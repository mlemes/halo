# SPDX-License-Identifier: Apache-2.0
"""Train-only citation diagnostic. Produces aggregate counts, never labels or training rewards."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import audited_rl
import audited_score as score
import redesign_score
import visible_ids
from audited_wc import normalized_id

from fund_terms.results import signal_v6

ROLLOUTS = "f25e3aeef42f4423d5b8809d533f80b871f4dcb3f2ef338d55dd9428a2c3f708"


def compatible(pred, ref, document):
    """Necessary conditions on the original unmarked filing, granting perfect alias and wording reviews."""
    if pred["type"] != ref["type"]:
        return False
    if f"[{normalized_id(ref['clause_id'])}]" in document:
        raise ValueError("this bound only applies to unprinted reference clauses")
    if score._ids(pred, "provision_ids") != score._ids(ref, "provision_ids"):
        return False
    if ref["type"] == score.MISSING:
        return True
    span, target = pred["edit"]["current_span"], ref["edit"]["current_span"]
    return span in document and (span == target or (span in target and len(span) >= max(16, len(target) / 2)))


def summarize(original, country, gold, answers):
    marked, passages = visible_ids.mark(original, country)
    filing = "".join(passages.values())
    # Include the footer in the permissive bound, just as audited_score does.
    marker = score.DOCUMENT.search(original)
    if marker is None:
        raise ValueError("missing document marker")
    document = original[marker.end() :]
    scores = [redesign_score.task_score(marked, gold, answer) for answer in answers]
    refs = gold["findings"]
    pair = sum(item["correct"] for item in scores) >= 2
    tallies = Counter(
        groups=1,
        valid=sum(item["valid"] for item in scores),
        correct=sum(item["correct"] for item in scores),
        pairs=int(pair),
        positive=sum(item["reward"] > 0 for item in scores),
        unchanged_possible=int(bool(signal_v6.possible(scores))),
    )
    any_match = not refs
    visible_match = False
    for answer, item in zip(answers, scores, strict=True):
        parsed = score._parse(answer)
        if parsed is None:
            continue
        for pred in parsed["findings"]:
            clause = normalized_id(pred["clause_id"]) in passages
            ids = score._ids(pred, "document_evidence_ids")
            evidence = bool(ids) and ids <= passages.keys()
            tallies.update(
                findings=1, printed_clause=int(clause), printed_evidence=int(evidence), both=int(clause and evidence)
            )
            if pred["edit"]:
                span = pred["edit"]["current_span"]
                tallies.update(
                    edits=1,
                    edit_in_filing=int(span in filing),
                    edit_in_cited_passage=int(evidence and any(span in passages[key] for key in ids)),
                )
            if item["correct"] and any(compatible(pred, ref, document) for ref in refs):
                any_match = True
                visible_match |= clause and evidence
    # A blind quality preference cannot distinguish byte-identical correct answers.
    distinct = {answer for answer, item in zip(answers, scores, strict=True) if item["correct"]}
    tallies.update(
        upper=int(pair and any_match),
        distinct_upper=int(len(distinct) >= 2 and any_match),
        printed_subset=int(pair and visible_match),
    )
    if tallies["unchanged_possible"] > tallies["upper"]:
        raise ValueError("unexplained positive comparison under the pinned scorer")
    return tallies


def analyze(train, path):
    prompts = visible_ids.prompts(train)
    rows, digest = audited_rl._parse_jsonl(path)
    manifests, _ = audited_rl._parse_jsonl(Path(str(path) + ".manifest.json"))
    expected = audited_rl._manifest(prompts, visible_ids.MODEL, signal_v6.REVISION, signal_v6.EXPORT)
    if digest != ROLLOUTS or manifests != [dict(expected, rollouts_sha256=digest)]:
        raise ValueError("expected the frozen visible-ID answers and manifest")
    pool = audited_rl.load_pool(train, audited_rl.DEFAULT_POOL, 8)
    cases = pool[-len(prompts) :]
    common_sources = {case["source_sha256"] for case in pool[: -len(prompts)]} & {
        case["source_sha256"] for case in cases
    }
    counts = defaultdict(Counter)
    for case, row, prompt in zip(cases, rows, prompts, strict=True):
        answers = audited_rl._validate_rollout(row, prompt, visible_ids.MODEL, signal_v6.REVISION)
        gold = json.loads(case["messages"][1]["content"])
        country = case["country"]
        summary = summarize(case["messages"][0]["content"], country, gold, answers)
        counts[country].update(summary)
        counts[country + "/" + gold["overall"]].update(summary)
    return {
        "shared_sources": len(common_sources),
        "counts": counts,
        "rollouts_sha256": digest,
        "prompts_sha256": expected["prompts_sha256"],
    }


if __name__ == "__main__":
    print(json.dumps(analyze(Path(sys.argv[1]), Path(sys.argv[2])), indent=2, sort_keys=True))  # noqa: T201
