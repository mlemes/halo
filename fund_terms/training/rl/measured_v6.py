# SPDX-License-Identifier: Apache-2.0
"""Select balanced V6 training cases from measured score reports."""

import json
from collections import Counter
from collections.abc import Iterable

from audited_rl import _unique_object
from targeted_v6 import CELLS, _selection_hash

CASES_PER_CELL = 16
MIN_MEASURED_PER_COUNTRY = 16


def _priority(entry: tuple[dict, bool, bool]) -> tuple[bool, bool, bytes, str]:
    case, changed, contrast = entry
    return not contrast, not changed, _selection_hash(case), case["id"]


def select(cases: Iterable[dict], groups: Iterable[dict]) -> list[dict]:
    """Return 96 original cases paired with caller-scored groups, or raise ValueError."""
    try:
        pairs = zip(cases, groups, strict=True)
    except TypeError as error:
        raise ValueError("expected parallel iterables of train cases and scored groups") from error

    cells = {cell: [] for cell in CELLS}
    seen = set()
    for case, group in pairs:
        if not isinstance(case, dict) or case.get("split") != "train":
            raise ValueError("expected a train split case")
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id.strip() or case_id in seen:
            raise ValueError("train case IDs must be nonempty and distinct")
        seen.add(case_id)

        country = case.get("country")
        try:
            verdict = json.loads(case["messages"][1]["content"], object_pairs_hook=_unique_object)["overall"]
        except (IndexError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{case_id}: invalid reference verdict") from error
        cell = (country, verdict)
        if not isinstance(country, str) or not isinstance(verdict, str) or cell not in cells:
            raise ValueError(f"{case_id}: invalid country or verdict")
        if not isinstance(group, dict) or (group.get("case_id"), group.get("country"), group.get("verdict")) != (
            case_id,
            country,
            verdict,
        ):
            raise ValueError(f"{case_id}: scored group differs from its train case")
        changed, contrast = group.get("changed"), group.get("contrast")
        if not isinstance(changed, bool) or not isinstance(contrast, bool):
            raise ValueError(f"{case_id}: changed and contrast must be booleans")
        if contrast and (not changed or verdict == "approvable"):
            raise ValueError(f"{case_id}: contrast requires a changed group with a non-approval verdict")
        cells[country, verdict].append((case, changed, contrast))

    selected_cells = []
    measured = Counter()
    for (country, verdict), entries in cells.items():
        if len(entries) < CASES_PER_CELL:
            raise ValueError(f"{country}/{verdict}: expected at least {CASES_PER_CELL} train cases")
        selected = sorted(entries, key=_priority)[:CASES_PER_CELL]
        measured[country] += sum(contrast for _, _, contrast in selected)
        selected_cells.append(sorted((case for case, _, _ in selected), key=_selection_hash))
    for country, count in measured.items():
        if count < MIN_MEASURED_PER_COUNTRY:
            raise ValueError(f"{country}: selected {count} measured contrasts, need {MIN_MEASURED_PER_COUNTRY}")

    return [case for group in zip(*selected_cells, strict=True) for case in group]
