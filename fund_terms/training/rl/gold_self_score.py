# SPDX-License-Identifier: Apache-2.0
"""Score released gold answers on all validation cases and the seeded 800-case train sample."""

import argparse
import json
import random
from collections.abc import Iterable, Iterator
from pathlib import Path

from task_score import case_gold, case_prompt, task_score


def train_sample(path: Path) -> Iterator[dict]:
    """Sample row offsets so the full train split need not fit in memory."""
    with path.open("rb") as rows:
        offsets = []
        offset = 0
        for line in rows:
            if line.strip():
                offsets.append(offset)
            offset += len(line)
        for selected in random.Random(0).sample(offsets, 800):
            rows.seek(selected)
            yield json.loads(rows.readline())


def measure(cases: Iterable[dict]) -> tuple[int, int, int, int]:
    """Return exact matches and totals for individual findings and cases with findings."""
    exact_findings = total_findings = exact_cases = total_cases = 0
    for case in cases:
        gold, prompt = case_gold(case), case_prompt(case)
        findings = gold["findings"]
        for finding in findings:
            single = {**gold, "findings": [finding]}
            exact_findings += task_score(json.dumps(single), single, prompt) == 1.0
        total_findings += len(findings)
        if findings:
            exact_cases += task_score(json.dumps(gold), gold, prompt) == 1.0
            total_cases += 1
    return exact_findings, total_findings, exact_cases, total_cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="directory containing the released train.jsonl and validation.jsonl")
    dataset = parser.parse_args().dataset
    with (dataset / "validation.jsonl").open(encoding="utf-8") as validation:
        for split, cases in (
            ("validation", (json.loads(line) for line in validation if line.strip())),
            ("train (Random(0), 800 cases)", train_sample(dataset / "train.jsonl")),
        ):
            exact, total, exact_cases, total_cases = measure(cases)
            print(  # noqa: T201
                f"{split}: {exact}/{total} findings ({exact / total:.2%}), "
                f"{exact_cases}/{total_cases} cases with findings"
            )


if __name__ == "__main__":
    main()
