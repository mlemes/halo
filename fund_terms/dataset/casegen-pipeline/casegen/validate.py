"""Validate the generator responses against CASE_GENERATION_PROMPT.md.

Run:  python3 -m casegen.validate

Writes out/validation.jsonl (one row per filing with a receipt) and
out/rejected.json (the responses that must be resent with --retry-rejected).
"""

from __future__ import annotations

import collections
import json
from . import common, prompts

VERSION_LABELS = prompts.VERSION_NAMES
COMBINATION_NAMES = {
    7: ["viola_norma", "falso_alarme"],
    8: ["viola_norma", "contradiz_documento"],
    9: ["contradiz_documento", "falta_documento"],
    10: ["viola_norma", "reescrita_inofensiva"],
    11: ["viola_norma", "contradiz_documento", "falta_fato", "falso_alarme"],
}
RULE_MARKERS = ("240/26", "247/26", "Resolução CVM 240", "Resolução CVM 247", "Resolução CVM nº 240", "Resolução CVM nº 247")


def _content(receipt: dict) -> str | None:
    if not receipt or not receipt.get("attempts"):
        return None
    last = receipt["attempts"][-1]
    if last.get("http_status") != 200:
        return None
    text = last.get("response_text") or ""
    try:
        payload = json.loads(text)
        return payload["choices"][0]["message"]["content"]
    except (json.JSONDecodeError, KeyError, IndexError, TypeError):
        return None


def _finding_key(finding: dict) -> tuple:
    return (finding.get("type"), finding.get("clause_id"))


def _canonical(finding: dict) -> dict:
    edit = finding.get("edit")
    if isinstance(edit, dict):
        edit = {
            "current_span": common.normalize_ws(str(edit.get("current_span", ""))),
            "replacement_span": common.normalize_ws(str(edit.get("replacement_span", ""))),
        }
    return {
        "type": finding.get("type"),
        "clause_id": finding.get("clause_id"),
        "document_evidence_ids": sorted(finding.get("document_evidence_ids") or []),
        "provision_ids": sorted(finding.get("provision_ids") or []),
        "explanation": common.normalize_ws(str(finding.get("explanation", ""))),
        "edit": edit,
        "question": finding.get("question"),
    }


def _gold_repr(gold: dict) -> str:
    findings = [_canonical(finding) for finding in (gold.get("findings") or [])]
    findings.sort(key=lambda item: json.dumps(item, sort_keys=True))
    return json.dumps({"overall": gold.get("overall"), "findings": findings}, sort_keys=True, ensure_ascii=False)


def _expected_overall(findings: list[dict]) -> str:
    if not findings:
        return "approvable"
    if any(finding.get("type") == "conflict" for finding in findings):
        return "not_approvable"
    return "insufficient_information"


def _check_finding(finding: dict, where: str, errors: list[str], ruleset_ids: set[str]) -> None:
    if not isinstance(finding, dict):
        errors.append(f"{where}: finding is not an object")
        return
    if finding.get("type") not in ("conflict", "insufficient_information"):
        errors.append(f"{where}: wrong finding type {finding.get('type')!r}")
    if not isinstance(finding.get("clause_id"), str) or not finding.get("clause_id"):
        errors.append(f"{where}: missing clause_id")
    if not isinstance(finding.get("document_evidence_ids"), list) or not finding.get("document_evidence_ids"):
        errors.append(f"{where}: missing document_evidence_ids")
    provision_ids = finding.get("provision_ids")
    if not isinstance(provision_ids, list):
        errors.append(f"{where}: provision_ids is not a list")
        provision_ids = []
    for pid in provision_ids:
        if pid not in ruleset_ids:
            errors.append(f"{where}: provision_id {pid} is not in the supplied ruleset")
    if not isinstance(finding.get("explanation"), str) or len(finding.get("explanation", "")) < 5:
        errors.append(f"{where}: missing explanation")
    if finding.get("type") == "conflict":
        edit = finding.get("edit")
        if not isinstance(edit, dict) or not edit.get("current_span") or not isinstance(edit.get("replacement_span"), str):
            errors.append(f"{where}: conflict without a complete edit")
    elif finding.get("type") == "insufficient_information":
        if not isinstance(finding.get("question"), str) or not finding.get("question"):
            errors.append(f"{where}: insufficient_information without a question")


def _check_gold(gold, where: str, errors: list[str], ruleset_ids: set[str]) -> list[dict]:
    if not isinstance(gold, dict):
        errors.append(f"{where}: gold is not an object")
        return []
    findings = gold.get("findings")
    if not isinstance(findings, list):
        errors.append(f"{where}: findings is not a list")
        findings = []
    if gold.get("overall") not in ("approvable", "not_approvable", "insufficient_information"):
        errors.append(f"{where}: invalid overall {gold.get('overall')!r}")
    elif gold.get("overall") != _expected_overall(findings):
        errors.append(f"{where}: overall inconsistent with findings")
    for index, finding in enumerate(findings):
        _check_finding(finding, f"{where}/finding{index}", errors, ruleset_ids)
    return findings


def validate_payload(
    payload,
    row: dict,
    markdown: str,
    ruleset_ids: set[str],
    universe_ids: set[str],
    ruleset_lookup: dict[str, set[str]] | None = None,
) -> dict:
    errors: list[str] = []
    stats = {"versions": 0, "findings": 0, "cited": 0, "outside_ruleset": 0, "unknown": 0}

    def collect(finding, allowed=None):
        allowed = ruleset_ids if allowed is None else allowed
        for pid in finding.get("provision_ids") or []:
            stats["cited"] += 1
            if pid not in allowed:
                stats["outside_ruleset"] += 1
                if pid not in universe_ids:
                    stats["unknown"] += 1

    if not isinstance(payload, dict):
        return {"accepted": False, "errors": ["response is not a JSON object"], "stats": stats}

    expected = {
        "source_sha256": row["source_sha256"],
        "split": row["split"],
        "country": row["country"],
        "category": row["category"],
        "fund_family_id": row["family_id"],
        "review_date": row["review_date"],
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            errors.append(f"{key}: expected {value!r}, got {payload.get(key)!r}")

    versions = payload.get("versions")
    if not isinstance(versions, list):
        errors.append("versions is not a list")
        versions = []
    skipped = {}
    for item in payload.get("skipped") or []:
        if isinstance(item, dict) and item.get("version"):
            skipped[item["version"]] = item.get("reason", "")
    by_name = {}
    for index, item in enumerate(versions):
        if not isinstance(item, dict):
            errors.append(f"versions[{index}] is not an object")
            continue
        name = item.get("version")
        if name not in VERSION_LABELS:
            errors.append(f"versions[{index}]: unknown version {name!r}")
            continue
        if name in by_name:
            errors.append(f"duplicate version {name}")
        by_name[name] = item
        expected_id = f"{row['source_sha256']}-{VERSION_LABELS.index(name)}"
        if item.get("case_id") != expected_id:
            errors.append(f"{name}: case_id {item.get('case_id')!r} != {expected_id!r}")
    for name in VERSION_LABELS:
        if name not in by_name and name not in skipped:
            errors.append(f"missing version {name} (and not in skipped)")

    baseline = payload.get("baseline_findings")
    if not isinstance(baseline, list):
        errors.append("baseline_findings is not a list")
        baseline = []
    for index, finding in enumerate(baseline):
        _check_finding(finding, f"baseline/{index}", errors, ruleset_ids)
    stats["findings"] += len(baseline)
    for finding in baseline:
        if isinstance(finding, dict):
            collect(finding)
    baseline_keys = {_finding_key(finding) for finding in baseline if isinstance(finding, dict)}

    original = by_name.get("original")
    if original:
        if original.get("edit_applied") is not None:
            errors.append("original: edit_applied must be null")
        v0_findings = _check_gold(original.get("gold"), "original", errors, ruleset_ids)
        stats["versions"] += 1
        stats["findings"] += len(v0_findings)
        baseline_repr = sorted(
            json.dumps(_canonical(finding), sort_keys=True, ensure_ascii=False)
            for finding in baseline
            if isinstance(finding, dict)
        )
        original_repr = sorted(
            json.dumps(_canonical(finding), sort_keys=True, ensure_ascii=False)
            for finding in v0_findings
            if isinstance(finding, dict)
        )
        if baseline_repr != original_repr:
            stats["original_gold_replaced_by_baseline"] = 1  # assemble uses baseline_findings for version 0

    spans = []
    for name in VERSION_LABELS[1:]:
        item = by_name.get(name)
        if not item:
            continue
        stats["versions"] += 1
        findings = _check_gold(item.get("gold"), name, errors, ruleset_ids)
        stats["findings"] += len(findings)
        for finding in findings:
            if isinstance(finding, dict):
                collect(finding)
        edit = item.get("edit_applied")
        if not isinstance(edit, dict):
            errors.append(f"{name}: edit_applied is required")
            continue
        span = edit.get("original_span")
        if not isinstance(span, str) or not span:
            errors.append(f"{name}: empty original_span")
        else:
            located = common.locate_span(markdown, span)
            if len(located) != 1:
                errors.append(f"{name}: original_span occurs {len(located)} times in the document")
            if located:
                spans.append((located[0][0], located[0][1], name))
        if not isinstance(edit.get("new_span"), str):
            errors.append(f"{name}: empty new_span")

        introduced = [f for f in findings if isinstance(f, dict) and f.get("introduced_by_edit") is True]
        extra = [f for f in findings if isinstance(f, dict) and _finding_key(f) not in baseline_keys]
        if name in ("reescrita_inofensiva", "falso_alarme"):
            if introduced:
                errors.append(f"{name}: must not introduce findings")
            if extra:
                errors.append(f"{name}: adds findings beyond the baseline")
        else:
            if len(introduced) != 1:
                errors.append(f"{name}: expected exactly one finding with introduced_by_edit")
            elif len(extra) != 1:
                errors.append(f"{name}: expected exactly one new finding")
            expected_type = "conflict" if name in ("viola_norma", "contradiz_documento") else "insufficient_information"
            if introduced and introduced[0].get("type") != expected_type:
                errors.append(f"{name}: introduced finding must be {expected_type}")

    spans.sort()
    for (start_a, end_a, name_a), (start_b, end_b, name_b) in zip(spans, spans[1:]):
        if start_b < end_a:
            errors.append(f"{name_a} and {name_b}: edits overlap")
    clause_sets = {}
    for name in VERSION_LABELS[1:]:
        item = by_name.get(name)
        if not item:
            continue
        clause_ids = (item.get("touches") or {}).get("clause_ids") or []
        clause_sets[name] = set(clause_ids)
        provision_ids = (item.get("touches") or {}).get("provision_ids") or []
        for pid in provision_ids:
            if pid not in ruleset_ids:
                errors.append(f"{name}: touches unknown provision {pid}")
    names = [name for name in VERSION_LABELS[1:] if name in clause_sets]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            intersection = clause_sets[names[i]] & clause_sets[names[j]]
            if intersection:
                errors.append(f"{names[i]} and {names[j]} touch the same clause {sorted(intersection)}")

    new_rules = payload.get("new_rule_cases")
    if new_rules in (None, []):
        new_rules = []
    if not isinstance(new_rules, list):
        errors.append("new_rule_cases is not a list")
        new_rules = []
    if row["split"] != "test_oot":
        if new_rules:
            errors.append("new_rule_cases present outside test_oot")
        raw = json.dumps({k: v for k, v in payload.items() if k != "new_rule_cases"}, ensure_ascii=False)
        for marker in RULE_MARKERS:
            if marker in raw:
                errors.append(f"train/validation response mentions post-cutoff wording ({marker})")
    for index, case in enumerate(new_rules):
        where = f"new_rule_cases[{index}]"
        if not isinstance(case, dict):
            errors.append(f"{where}: not an object")
            continue
        if not str(case.get("case_id", "")).startswith(row["source_sha256"] + "-nr"):
            errors.append(f"{where}: bad case_id")
        if case.get("slice") not in ("fictional_amendment", "real_amendment", "unchanged_control"):
            errors.append(f"{where}: bad slice {case.get('slice')!r}")
        if case.get("kind") not in ("became_invalid", "became_valid", "control"):
            errors.append(f"{where}: bad kind {case.get('kind')!r}")
        case_review_date = case.get("review_date") or row["review_date"]
        case_ruleset_id = common.ruleset_id_for(row["country"], row["category"], case_review_date)
        case_ids = set(ruleset_ids)
        if ruleset_lookup:
            case_ids |= ruleset_lookup.get(case_ruleset_id, set())
        amendment = case.get("amendment")
        if not isinstance(amendment, dict):
            errors.append(f"{where}: missing amendment")
        else:
            pid = amendment.get("provision_id")
            if pid not in universe_ids:
                errors.append(f"{where}: amendment provision {pid} is unknown")
            if case.get("slice") == "fictional_amendment" and pid not in case_ids:
                errors.append(f"{where}: fictional amendment rewrites an unknown provision {pid}")
            if pid:
                case_ids.add(pid)
            if not amendment.get("new_text") or not amendment.get("old_text"):
                errors.append(f"{where}: amendment needs old_text and new_text")
            if amendment.get("old_text") == amendment.get("new_text"):
                errors.append(f"{where}: amendment changes nothing")
            if not amendment.get("in_force_from"):
                errors.append(f"{where}: amendment without in_force_from")
            else:
                if case.get("slice") == "fictional_amendment":
                    if amendment.get("fictional") is not True:
                        errors.append(f"{where}: fictional amendment must set fictional=true")
                    if amendment.get("in_force_from") <= row["review_date"]:
                        errors.append(f"{where}: fictional amendment must take effect after the filing review date")
                    if amendment.get("in_force_from") > case_review_date:
                        errors.append(f"{where}: fictional amendment is not in force on the case review date")
                if case.get("slice") == "real_amendment":
                    if amendment.get("fictional") is not False:
                        errors.append(f"{where}: real amendment must set fictional=false")
                    if amendment.get("in_force_from") > case_review_date:
                        errors.append(f"{where}: real amendment is not in force on the review date")
        gold = case.get("gold")
        old = case.get("gold_under_old_wording")
        gold_findings = _check_gold(gold, f"{where}.gold", errors, case_ids)
        old_findings = _check_gold(old, f"{where}.old", errors, case_ids)
        for finding in gold_findings + old_findings:
            if isinstance(finding, dict):
                collect(finding, case_ids)
        same = _gold_repr(gold or {}) == _gold_repr(old or {})
        if case.get("kind") == "control" and not same:
            errors.append(f"{where}: control must answer the same under old and new wording")
        if case.get("kind") in ("became_invalid", "became_valid") and same:
            errors.append(f"{where}: {case.get('kind')} must differ under old and new wording")
        if case.get("slice") == "real_amendment":
            if row["split"] != "test_oot" or row["country"] != "BR" or row["category"] != "FIDC":
                errors.append(f"{where}: real_amendment is only valid for BR FIDC in test_oot")

    fatal, dropped_versions, dropped_cases, combination_only = classify_errors(errors)
    stats["dropped_versions"] = len(dropped_versions)
    stats["dropped_new_rule_cases"] = len(dropped_cases)
    return {
        "accepted": not fatal,
        "errors": errors,
        "fatal_errors": fatal,
        "dropped_versions": sorted(dropped_versions),
        "dropped_new_rule_cases": sorted(dropped_cases),
        "combination_warnings": combination_only,
        "stats": stats,
    }


def classify_errors(errors: list[str]) -> tuple[list[str], set[str], set[int], list[str]]:
    """Split errors into filing-level failures and droppable parts.

    A bad single version is dropped (with the combinations that need it), a bad
    new-rule case is dropped, and clause/edit overlaps only block combinations,
    which the assembler re-checks. Anything about the original, the baseline or
    the response shape rejects the whole filing.
    """
    fatal: list[str] = []
    versions: set[str] = set()
    cases: set[int] = set()
    combination_only: list[str] = []
    singles = set(VERSION_LABELS[1:])
    for error in errors:
        if "touch the same clause" in error or "edits overlap" in error:
            combination_only.append(error)
            continue
        head = error.split(":", 1)[0]
        root = head.split("/", 1)[0].split(".", 1)[0]
        if root in singles:
            versions.add(root)
        elif root.startswith("new_rule_cases["):
            try:
                cases.add(int(root[len("new_rule_cases["):].split("]", 1)[0]))
            except ValueError:
                fatal.append(error)
        else:
            fatal.append(error)
    return fatal, versions, cases, combination_only


def run() -> dict:
    splits = common.load_splits()
    provisions = common.load_provisions()
    ruleset_ids: dict[str, set[str]] = collections.defaultdict(set)
    for info in provisions:
        ruleset_ids[info["ruleset_id"]].add(info["provision_id"])
    universe = {info["provision_id"] for info in provisions}

    results = []
    rejected = []
    counts = collections.Counter()
    coverage = collections.Counter()
    errors_by_kind = collections.Counter()
    for filing in common.iter_filings(with_markdown=True):
        sha = filing["source_sha256"]
        row = splits.get(sha)
        if not row:
            continue
        receipt = None
        path = common.out_dir() / "receipts" / f"{sha}.json"
        if path.exists():
            receipt = json.loads(path.read_text(encoding="utf-8"))
        if receipt is None:
            counts["no_receipt"] += 1
            continue
        content = _content(receipt)
        if content is None:
            error = "request failed or response was not valid chat JSON"
            rejected.append({"source_sha256": sha, "split": row["split"], "model": (receipt or {}).get("model") or row["generator_model"], "errors": [error]})
            results.append(
                {"source_sha256": sha, "split": row["split"], "ruleset_id": row["ruleset_id"],
                 "accepted": False, "errors": [error], "stats": {}}
            )
            counts["rejected"] += 1
            errors_by_kind["transport"] += 1
            continue
        try:
            payload = json.loads(content)
        except json.JSONDecodeError as error:
            failure = f"response content is not JSON: {error}"
            rejected.append({"source_sha256": sha, "split": row["split"], "model": (receipt or {}).get("model") or row["generator_model"], "errors": [failure]})
            results.append(
                {"source_sha256": sha, "split": row["split"], "ruleset_id": row["ruleset_id"],
                 "accepted": False, "errors": [failure], "stats": {}}
            )
            counts["rejected"] += 1
            errors_by_kind["json"] += 1
            continue
        outcome = validate_payload(
            payload,
            row,
            filing["markdown"],
            ruleset_ids[row["ruleset_id"]],
            universe,
            ruleset_lookup=ruleset_ids,
        )
        results.append(
            {
                "source_sha256": sha,
                "split": row["split"],
                "ruleset_id": row["ruleset_id"],
                "accepted": outcome["accepted"],
                "errors": outcome["errors"],
                "fatal_errors": outcome.get("fatal_errors", outcome["errors"]),
                "dropped_versions": outcome.get("dropped_versions", []),
                "dropped_new_rule_cases": outcome.get("dropped_new_rule_cases", []),
                "stats": outcome["stats"],
            }
        )
        coverage["cited"] += outcome["stats"].get("cited", 0)
        coverage["outside_ruleset"] += outcome["stats"].get("outside_ruleset", 0)
        coverage["unknown"] += outcome["stats"].get("unknown", 0)
        if outcome["accepted"]:
            counts["accepted"] += 1
        else:
            counts["rejected"] += 1
            rejected.append(
                {
                    "source_sha256": sha,
                    "split": row["split"],
                    "model": (receipt or {}).get("model") or row["generator_model"],
                    "errors": outcome["errors"],
                }
            )
            for error in outcome["errors"]:
                errors_by_kind[error.split(":")[0].strip()] += 1

    common.write_jsonl(common.out_dir() / "validation.jsonl", results)
    common.write_json(common.out_dir() / "rejected.json", {"rejected": rejected})
    return {
        "counts": dict(counts),
        "coverage": dict(coverage),
        "errors_by_kind": errors_by_kind.most_common(10),
        "rejected": rejected,
    }


def main(argv=None) -> int:
    import argparse
    import os

    parser = argparse.ArgumentParser(description="Validate the generator responses.")
    parser.add_argument("--inputs")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    if args.inputs:
        os.environ["CASEGEN_INPUTS"] = args.inputs
    if args.out:
        os.environ["CASEGEN_OUT"] = args.out
    summary = run()
    counts = summary["counts"]
    print(
        f"accepted {counts.get('accepted', 0)}, rejected {counts.get('rejected', 0)}, "
        f"without receipt {counts.get('no_receipt', 0)}"
    )
    coverage = summary["coverage"]
    print(
        f"cited provisions {coverage.get('cited', 0)}, outside the fixed ruleset "
        f"{coverage.get('outside_ruleset', 0)} (unknown {coverage.get('unknown', 0)})"
    )
    if summary["errors_by_kind"]:
        print("top errors:", ", ".join(f"{name} ({count})" for name, count in summary["errors_by_kind"]))
    print(f"wrote {common.out_dir() / 'validation.jsonl'} and rejected.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
