"""Assemble the supervised pairs from validated generator responses.

Run:  python3 -m casegen.assemble

Writes out/dataset/{train,validation,test}.jsonl, out/dataset/summary.md and
out/dataset/assembly.json (skipped versions/combinations and stats).
"""

from __future__ import annotations

import collections
import json

from . import common, prompts, validate as validation

CASES_PER_FILING = 12
TEST_CASES_PER_FILING = 15


def _strip_annotation(finding: dict) -> dict:
    return {
        "type": finding.get("type"),
        "clause_id": finding.get("clause_id"),
        "document_evidence_ids": finding.get("document_evidence_ids") or [],
        "provision_ids": finding.get("provision_ids") or [],
        "explanation": finding.get("explanation"),
        "edit": finding.get("edit"),
        "question": finding.get("question"),
    }


def _answer(gold: dict) -> dict:
    findings = [_strip_annotation(finding) for finding in (gold.get("findings") or [])]
    return {"overall": gold.get("overall") or validation._expected_overall(findings), "findings": findings}


def _keys(findings: list[dict]) -> set[tuple]:
    return {(finding.get("type"), finding.get("clause_id")) for finding in findings if isinstance(finding, dict)}


def _apply_edits(markdown: str, edits: list[dict]) -> str:
    """Apply edits to the original in descending position order."""
    positioned = []
    for edit in edits:
        span = edit["original_span"]
        located = common.locate_span(markdown, span)
        if not located:
            raise ValueError(f"edit span not found: {span[:80]!r}")
        start, end = located[0]
        positioned.append((start, end, span, edit["new_span"]))
    positioned.sort(reverse=True)
    result = markdown
    for start, end, span, replacement in positioned:
        result = result[:start] + replacement + result[end:]
    return result


def independent(versions: list[dict], selected: list[str]) -> tuple[bool, str]:
    """Check that the selected single versions can be combined."""
    chosen = [version for version in versions if version.get("version") in selected]
    if len(chosen) != len(selected):
        return False, "a required single version was skipped"
    spans = []
    clauses = []
    for version in chosen:
        edit = version.get("edit_applied") or {}
        span = edit.get("original_span")
        if not span:
            return False, f"{version.get('version')}: missing edit span"
        spans.append(span)
        clause_ids = set((version.get("touches") or {}).get("clause_ids") or [])
        clauses.append((version.get("version"), clause_ids))
        for other in version.get("interacts_with") or []:
            if other in selected and other != version.get("version"):
                return False, f"{version.get('version')} interacts with {other}"
    for i in range(len(spans)):
        for j in range(i + 1, len(spans)):
            if spans[i] in spans[j] or spans[j] in spans[i]:
                return False, "edit spans overlap"
    for i in range(len(clauses)):
        for j in range(i + 1, len(clauses)):
            if clauses[i][1] & clauses[j][1]:
                return False, f"versions {clauses[i][0]} and {clauses[j][0]} touch the same clause"
            provisions_i = set((chosen[i].get("touches") or {}).get("provision_ids") or [])
            provisions_j = set((chosen[j].get("touches") or {}).get("provision_ids") or [])
            if provisions_i & provisions_j:
                return False, "edits touch the same provision"
    return True, ""


def _amend_ruleset(ruleset_text: str, amendment: dict) -> tuple[str | None, str]:
    pid = amendment.get("provision_id")
    new_text = amendment.get("new_text") or ""
    old_text = amendment.get("old_text") or ""
    label = amendment.get("resolution_label") or "amendment"
    in_force = amendment.get("in_force_from") or "?"
    kind = "ficcional" if amendment.get("fictional") else "real"
    note = f"# Alteração ({kind}): {label}, vigente a partir de {in_force}."
    lines = ruleset_text.splitlines()
    for index, line in enumerate(lines):
        if line.startswith(f"[{pid}] "):
            lines[index : index + 1] = [f"[{pid}] {common.normalize_ws(new_text)}", note]
            return "\n".join(lines) + "\n", ""
    if old_text and ruleset_text.count(old_text) == 1:
        return ruleset_text.replace(old_text, common.normalize_ws(new_text) + "\n" + note, 1), ""
    return None, f"amendment provision {pid} not found in the ruleset"


def _case(
    row: dict,
    case_id: str,
    version,
    version_label: str,
    review_date: str,
    ruleset_id: str,
    slice_name: str,
    prompt: str,
    answer: dict,
) -> dict:
    return {
        "id": case_id,
        "split": row["split"],
        "country": row["country"],
        "category": row["category"],
        "fund_family_id": row["family_id"],
        "source_sha256": row["source_sha256"],
        "version": version,
        "version_label": version_label,
        "review_date": review_date,
        "ruleset_id": ruleset_id,
        "slice": slice_name,
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)},
        ],
    }


def run() -> dict:
    splits = common.load_splits()
    accepted = {}
    for row in common.read_jsonl(common.out_dir() / "validation.jsonl"):
        if row.get("accepted"):
            accepted[row["source_sha256"]] = row
    rulesets: dict[str, str] = {}
    report = {"skipped": [], "stats": collections.Counter(), "files": []}
    cases: dict[str, list[dict]] = {"train": [], "validation": [], "test_oot": []}

    for filing in common.iter_filings(with_markdown=True):
        sha = filing["source_sha256"]
        validation_row = accepted.get(sha)
        if not validation_row:
            continue
        row = splits[sha]
        receipt_path = common.out_dir() / "receipts" / f"{sha}.json"
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        content = validation._content(receipt)
        if content is None:
            continue
        payload = json.loads(content)
        if row["ruleset_id"] not in rulesets:
            rulesets[row["ruleset_id"]] = common.load_ruleset_text(row["ruleset_id"])
        ruleset_text = rulesets[row["ruleset_id"]]
        markdown = filing["markdown"]
        dropped = set(validation_row.get("dropped_versions") or [])
        dropped_cases = set(validation_row.get("dropped_new_rule_cases") or [])
        versions = [item for item in (payload.get("versions") or []) if item.get("version") not in dropped]
        by_name = {item["version"]: item for item in versions if item.get("version")}
        baseline = payload.get("baseline_findings") or []
        baseline_keys = _keys(baseline)

        for name in prompts.VERSION_NAMES:
            item = by_name.get(name)
            if not item:
                reason = "failed validation" if name in dropped else "skipped by generator"
                report["skipped"].append({"source_sha256": sha, "version": name, "reason": reason})
                continue
            index = prompts.VERSION_NAMES.index(name)
            edit = item.get("edit_applied")
            document = markdown if not edit else _apply_edits(markdown, [edit])
            prompt = prompts.reviewer_prompt(row["country"], ruleset_text, document, row["review_date"])
            case_id = item.get("case_id") or f"{sha}-{index}"
            cases[row["split"]].append(
                _case(
                    row,
                    case_id,
                    index,
                    name,
                    row["review_date"],
                    row["ruleset_id"],
                    "standard",
                    prompt,
                    _answer({"findings": baseline} if name == "original" else (item.get("gold") or {})),
                )
            )
            report["stats"]["standard"] += 1

        for combo, names in validation.COMBINATION_NAMES.items():
            ok, reason = independent(versions, names)
            if not ok:
                report["skipped"].append(
                    {"source_sha256": sha, "version": f"combination_{combo}", "reason": reason}
                )
                continue
            edits = [by_name[name]["edit_applied"] for name in names]
            document = _apply_edits(markdown, edits)
            prompt = prompts.reviewer_prompt(row["country"], ruleset_text, document, row["review_date"])
            introduced = []
            removed = set()
            for name in names:
                gold = by_name[name].get("gold") or {}
                findings = gold.get("findings") or []
                introduced.extend(
                    finding for finding in findings if finding.get("introduced_by_edit") is True
                )
                removed |= baseline_keys - _keys(findings)
            seen = set()
            merged = [
                finding
                for finding in baseline
                if not any(key in removed for key in _keys([finding]))
            ]
            for finding in introduced:
                key = _keys([finding])
                if key in removed or key in seen:
                    continue
                seen |= key
                merged.append(finding)
            answer = {
                "overall": validation._expected_overall(merged),
                "findings": [_strip_annotation(finding) for finding in merged],
            }
            cases[row["split"]].append(
                _case(
                    row,
                    f"{sha}-{combo}",
                    combo,
                    f"combination_{combo}",
                    row["review_date"],
                    row["ruleset_id"],
                    "combination",
                    prompt,
                    answer,
                )
            )
            report["stats"]["combination"] += 1

        for index, case in enumerate(payload.get("new_rule_cases") or []):
            if row["split"] != "test_oot" or index in dropped_cases:
                continue
            amendment = case.get("amendment") or {}
            review_date = case.get("review_date") or row["review_date"]
            case_ruleset_id = common.ruleset_id_for(row["country"], row["category"], review_date)
            if case_ruleset_id not in rulesets:
                rulesets[case_ruleset_id] = common.load_ruleset_text(case_ruleset_id)
            amended, reason = _amend_ruleset(rulesets[case_ruleset_id], amendment)
            if amended is None:
                report["skipped"].append(
                    {"source_sha256": sha, "version": case.get("case_id"), "reason": reason}
                )
                continue
            edit = case.get("edit_applied")
            document = markdown if not edit else _apply_edits(markdown, [edit])
            prompt = prompts.reviewer_prompt(row["country"], amended, document, review_date)
            cases[row["split"]].append(
                _case(
                    row,
                    case.get("case_id") or f"{sha}-nr{index + 1}",
                    12 + index,
                    f"{case.get('slice')}:{case.get('kind')}",
                    review_date,
                    case_ruleset_id,
                    case.get("slice") or "new_rule",
                    prompt,
                    _answer(case.get("gold") or {}),
                )
            )
            report["stats"][case.get("slice") or "new_rule"] += 1

    for split in cases:
        cases[split].sort(
            key=lambda case: (
                case["country"],
                case["category"],
                case["fund_family_id"],
                case["source_sha256"],
                case["version"],
            )
        )
        filename = "test" if split == "test_oot" else split
        path = common.dataset_dir() / f"{filename}.jsonl"
        common.write_jsonl(path, cases[split])
        report["files"].append({"split": split, "path": str(path), "cases": len(cases[split])})

    serializable = {
        "skipped": report["skipped"],
        "stats": dict(report["stats"]),
        "files": report["files"],
    }
    common.write_json(common.dataset_dir() / "assembly.json", serializable)
    common.write_text(common.dataset_dir() / "summary.md", _summary(cases, report))
    return {"cases": {split: len(rows) for split, rows in cases.items()}, "report": report}


def _summary(cases: dict[str, list[dict]], report: dict) -> str:
    labels = list(prompts.VERSION_NAMES) + [f"comb_{i}" for i in range(7, 12)] + ["new_rule"]
    table = collections.defaultdict(lambda: collections.Counter())
    for split, rows in cases.items():
        for case in rows:
            version = case["version"]
            key = (split, case["country"], case["category"])
            table[key][version] += 1
    lines = [
        "# Dataset summary",
        "",
        "Generated by `python3 -m casegen.assemble`.",
        "",
        "| Split | Country | Category | " + " | ".join(labels) + " | Total |",
        "|---|---|---|" + "---:|" * (len(labels) + 1),
    ]
    for key in sorted(table):
        counts = table[key]
        values = [counts[i] for i in range(7)] + [counts[i] for i in range(7, 12)]
        values.append(sum(counts[i] for i in range(12, 100)))
        total = sum(values)
        lines.append(
            f"| {key[0]} | {key[1]} | {key[2]} | " + " | ".join(str(value) for value in values) + f" | {total} |"
        )
    lines += ["", "## Tokens per split (chars/4, includes both messages)", "", "| Split | Cases | Prompt chars | Est. tokens |", "|---|---:|---:|---:|"]
    for split, rows in cases.items():
        chars = sum(len(case["messages"][0]["content"]) + len(case["messages"][1]["content"]) for case in rows)
        lines.append(f"| {split} | {len(rows)} | {chars:,} | {chars // 4:,} |")
    skipped = report["skipped"]
    lines += [
        "",
        "## Assembly notes",
        "",
        f"- Standard versions: {report['stats'].get('standard', 0)}",
        f"- Combinations: {report['stats'].get('combination', 0)}",
        f"- New-rule cases: "
        f"real={report['stats'].get('real_amendment', 0)}, "
        f"fictional={report['stats'].get('fictional_amendment', 0)}, "
        f"control={report['stats'].get('unchanged_control', 0)}",
        f"- Skipped versions/combinations: {len(skipped)} (details in `assembly.json`)",
        "",
        "New-rule cases are marked by `slice` (`real_amendment`,",
        "`fictional_amendment`, `unchanged_control`); fictional amendments are also",
        "labelled inside the ruleset text shown to the reviewer.",
        "",
        "Reviewer prompts contain only the instructions, the ruleset, the document",
        "version and the review date; annotations (`original_span`,",
        "`introduced_by_edit`, `baseline_findings`, `ambiguity_note`) stay on the",
        "annotation side.",
        "",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    import argparse
    import os

    parser = argparse.ArgumentParser(description="Assemble the training pairs.")
    parser.add_argument("--inputs")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    if args.inputs:
        os.environ["CASEGEN_INPUTS"] = args.inputs
    if args.out:
        os.environ["CASEGEN_OUT"] = args.out
    result = run()
    print("cases: " + ", ".join(f"{split} {count}" for split, count in result["cases"].items()))
    print(f"wrote {common.dataset_dir()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
