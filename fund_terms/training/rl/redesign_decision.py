"""Post-run decisions from independently labeled, paired validation answers."""

from collections import defaultdict
from math import fsum
from statistics import mean

from fteval.metrics import VERDICTS, cluster_draws, clustered_ci

ARMS = ("sft", "a", "b")
COUNTRIES = ("BR", "US")
COMPARISONS = (("a", "sft"), ("b", "a"), ("b", "sft"))
MIN_USEFUL_GAIN = 0.05
MAX_ERROR_INCREASE = 0.01


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _count(value):
    return type(value) is int and value >= 0


def _final_checkpoints(checkpoints):
    if not isinstance(checkpoints, dict) or checkpoints.keys() != set(ARMS):
        return False
    if not all(
        isinstance(entry, dict)
        and _text(entry.get("id"))
        and _count(entry.get("step"))
        and _count(entry.get("final_step"))
        and entry["step"] == entry["final_step"]
        for entry in checkpoints.values()
    ):
        return False
    return len({entry["id"] for entry in checkpoints.values()}) == len(ARMS) and (
        checkpoints["a"]["step"] == checkpoints["b"]["step"] > 0
    )


def _labeled_metrics(row, answer, shortcut_names):
    if not isinstance(answer, dict) or "verdict" not in answer:
        raise ValueError("invalid or incomplete independent answer labels")
    predicted, matched, useful = (answer.get(k) for k in ("predicted_findings", "matched_strict", "useful_gaps"))
    verdict, parsed, false_accusation, shortcuts = (
        answer.get(k) for k in ("verdict", "parsed", "false_accusation", "shortcuts")
    )
    gold_findings, gold_gaps = row["gold_findings"], row["gold_gaps"]
    if (
        type(parsed) is not bool
        or type(false_accusation) is not bool
        or type(answer.get("seed")) is not int
        or answer["seed"] != row["seed"]
        or type(predicted) is not int
        or type(matched) is not int
        or type(useful) is not int
        or min(predicted, matched, useful) < 0
        or matched > min(predicted, gold_findings)
        or useful > min(predicted, gold_gaps)
        or (false_accusation and not predicted)
        or not isinstance(shortcuts, dict)
        or shortcuts.keys() != shortcut_names
        or any(type(v) is not bool for v in shortcuts.values())
        or (parsed and (verdict not in VERDICTS or (verdict == "approvable") != (predicted == 0)))
        or (parsed and verdict == "not_approvable" and useful == predicted)
        or (not parsed and (verdict is not None or predicted or any(shortcuts.values())))
    ):
        raise ValueError("invalid or incomplete independent answer labels or mismatched seed")
    total_findings = predicted + gold_findings
    strict_f1 = (2 * matched / total_findings if total_findings else 1.0) if parsed else 0.0
    clean = row["gold_verdict"] == "approvable"
    return {
        "useful_question": useful / gold_gaps if gold_gaps else None,
        "false_approval": int(verdict == "approvable") if not clean else None,
        "false_accusation": int(false_accusation) if clean else None,
        "strict_f1": strict_f1,
        **{f"shortcut:{name}": int(value) for name, value in shortcuts.items()},
    }


def _metric_report(rows, metric, samples, seed, *, matched_seeds):
    eligible = [
        (family, [arms[arm][metric] for arm in ARMS]) for family, arms in rows if arms["sft"][metric] is not None
    ]
    families = sorted({family for family, _ in eligible})
    observations = eligible if matched_seeds else []
    draws = cluster_draws(families, samples, seed) if observations and len(families) >= 2 else None
    rates = dict.fromkeys(ARMS)
    if observations:
        rates = {arm: mean(values[i] for _, values in observations) for i, arm in enumerate(ARMS)}
    paired = {}
    for left, right in COMPARISONS:
        clusters = defaultdict(list)
        i, j = ARMS.index(left), ARMS.index(right)
        for family, values in observations:
            clusters[family].append(values[i] - values[j])
        totals = {family: (fsum(values), len(values)) for family, values in clusters.items()}
        paired[f"{left}-{right}"] = {
            "delta": fsum(total for total, _ in totals.values()) / len(observations) if observations else None,
            "ci95": clustered_ci(totals, draws) if draws else None,
        }
    return {"filings": len(eligible), "families": len(families), "rates": rates, "paired": paired}


def _mean_over_seeds(variants):
    first = next(iter(variants.values()))
    return {
        arm: {
            metric: mean(answers[arm][metric] for answers in variants.values()) if value is not None else None
            for metric, value in first[arm].items()
        }
        for arm in ARMS
    }


def evaluate(rows, *, checkpoints=None, evidence=None, shortcut_evidence=None, samples=1000, seed=1234):
    """Report paired metrics and gate decisions from one row per filing and seed.

    Each row has case_id, seed, family (global ID), country, gold_verdict,
    gold_findings, gold_gaps and answers keyed by sft/a/b. Each answer repeats
    the seed and has verdict (null for unparsed), parsed, predicted_findings,
    matched_strict, a count of distinct useful_gaps covered, false_accusation
    and a common mapping of named shortcut Booleans. Unparsed answers have
    zero counts and false flags. Rates and intervals require every filing to
    cover the same seeds. Rates average over seeds within a filing. Useful-question
    coverage includes gaps on rejections. False-accusation rates use clean
    filings and false-approval rates use non-clean filings.

    Checkpoints pin id, step and final_step per arm. Evidence carries a nonempty
    label_set_id and independently attested blind, fresh and independent
    Booleans. Shortcut evidence maps the named shortcut to a separately
    confirmed record with evidence_id and independent=True.
    """
    if type(samples) is not int or samples < 2 or type(seed) is not int:
        raise ValueError("expected at least two bootstrap draws and an integer seed")
    filings = {}
    by_case = defaultdict(dict)
    shortcut_names = None
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("invalid filing identity, strata or paired answers")
        case_id, row_seed, family, country = (row.get(k) for k in ("case_id", "seed", "family", "country"))
        verdict, gold_findings, gold_gaps = (row.get(k) for k in ("gold_verdict", "gold_findings", "gold_gaps"))
        answers = row.get("answers")
        if (
            not _text(case_id)
            or type(row_seed) is not int
            or not _text(family)
            or country not in COUNTRIES
            or verdict not in VERDICTS
            or type(gold_findings) is not int
            or type(gold_gaps) is not int
            or gold_gaps < 0
            or gold_gaps > gold_findings
            or ("gap" in row and row["gap"] is not bool(gold_gaps))
            or (verdict == "approvable") != (gold_findings == 0)
            or (verdict == "not_approvable") != (gold_gaps < gold_findings)
            or not isinstance(answers, dict)
            or answers.keys() != set(ARMS)
        ):
            raise ValueError("invalid filing identity, strata or paired answers")
        filing = family, country, verdict, gold_findings, gold_gaps
        if filings.setdefault(case_id, filing) != filing or row_seed in by_case[case_id]:
            raise ValueError("filing labels differ across seeds or case/seed pair is duplicated")
        if shortcut_names is None:
            names = answers["sft"].get("shortcuts") if isinstance(answers["sft"], dict) else None
            if not isinstance(names, dict) or any(not _text(name) for name in names):
                raise ValueError("expected named shortcut labels")
            shortcut_names = set(names)
        by_case[case_id][row_seed] = {arm: _labeled_metrics(row, answers[arm], shortcut_names) for arm in ARMS}

    by_country = {country: [] for country in COUNTRIES}
    defect_families = {country: set() for country in COUNTRIES}
    for case_id, (family, country, verdict, _, _) in filings.items():
        by_country[country].append((family, _mean_over_seeds(by_case[case_id])))
        if verdict == "not_approvable":
            defect_families[country].add(family)
    shortcut_names = sorted(shortcut_names or ())
    all_metrics = ("useful_question", "false_approval", "false_accusation", "strict_f1")
    metrics = (*all_metrics, *(f"shortcut:{name}" for name in shortcut_names))
    slices = {"all": [row for country in COUNTRIES for row in by_country[country]], **by_country}
    matched_seeds = len({frozenset(variants) for variants in by_case.values()}) == 1
    report = {
        scope: {metric: _metric_report(data, metric, samples, seed, matched_seeds=matched_seeds) for metric in metrics}
        for scope, data in slices.items()
    }
    evidence = evidence if isinstance(evidence, dict) else {}
    checks = {
        "validation_evidence": _text(evidence.get("label_set_id"))
        and all(evidence.get(k) is True for k in ("blind", "fresh", "independent")),
        "final_checkpoints": _final_checkpoints(checkpoints),
        "matched_seeds": matched_seeds,
        "subsets": bool(shortcut_names)
        and all(
            len(defect_families[country]) >= 2
            and report[country]["false_accusation"]["families"] >= 2
            and report[country]["useful_question"]["families"] >= 2
            for country in COUNTRIES
        ),
    }
    ready = all(checks.values())
    overall = report["all"]
    useful = overall["useful_question"]["paired"]["b-a"]
    checks["useful_question"] = (
        ready and useful["delta"] >= MIN_USEFUL_GAIN and useful["ci95"] is not None and useful["ci95"][0] > 0
    )
    for metric in ("false_approval", "false_accusation"):
        deltas = [overall[metric]["paired"][f"b-{arm}"]["delta"] for arm in ("a", "sft")]
        checks[metric] = ready and all(delta <= MAX_ERROR_INCREASE for delta in deltas)
    f1_delta = overall["strict_f1"]["paired"]["b-sft"]["delta"]
    checks["strict_f1"] = ready and f1_delta >= 0

    passed = all(checks.values())
    shortcut_evidence = shortcut_evidence if isinstance(shortcut_evidence, dict) else {}
    prevention = []
    for name in shortcut_names:
        confirmation = shortcut_evidence.get(name)
        changes = overall[f"shortcut:{name}"]["paired"]
        if (
            passed
            and isinstance(confirmation, dict)
            and confirmation.get("independent") is True
            and _text(confirmation.get("evidence_id"))
            and changes["a-sft"]["delta"] > 0
            and changes["b-a"]["delta"] < 0
        ):
            prevention.append(name)
    return {"passed": passed, "checks": checks, "metrics": report, "prevention": prevention}
