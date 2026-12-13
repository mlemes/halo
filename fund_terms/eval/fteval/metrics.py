import math
import random
import statistics

METRICS = ["parse_rate", "verdict_accuracy", "verdict_macro_f1", "finding_precision_strict", "finding_recall_strict", "finding_f1_strict", "finding_precision_lenient", "finding_recall_lenient", "finding_f1_lenient", "recall_conflict_strict", "recall_insufficient_strict", "citation_existence", "clean_case_false_alarm_rate", "edit_length_ratio", "invalid_findings", "errors", "truncated_rate"]


def div(a, b, empty=0.0):
    return a / b if b else empty


def f1(p, r):
    return 2*p*r/(p+r) if p+r else 0.0


def slice_rows(rows):
    result = {"all": rows}
    for value in ("BR", "US"): result["country:"+value] = [r for r in rows if r["country"] == value]
    for field in ("slice", "version_label"):
        for value in sorted({r[field] for r in rows}): result[field+":"+str(value)] = [r for r in rows if r[field] == value]
    result["n_gold:0"] = [r for r in rows if r["gold"] == 0]
    result["n_gold:1-2"] = [r for r in rows if 1 <= r["gold"] <= 2]
    result["n_gold:3+"] = [r for r in rows if r["gold"] >= 3]
    return result


def calculate(rows):
    n = len(rows)
    g = sum(r["gold"] for r in rows); p = sum(r["pred"] for r in rows)
    ms, ml = sum(r["matched_strict"] for r in rows), sum(r["matched_lenient"] for r in rows)
    ps, rs = div(ms,p,1.0 if p == 0 and g == 0 else 0), div(ms,g,1.0 if p == 0 and g == 0 else 0)
    pl, rl = div(ml,p,1.0 if p == 0 and g == 0 else 0), div(ml,g,1.0 if p == 0 and g == 0 else 0)
    type_recall={}
    for t in ("conflict", "insufficient_information"):
        tg=sum(r["gold_type_"+t] for r in rows); tm=sum(r["matched_type_"+t] for r in rows)
        type_recall[t]=div(tm,tg,0.0)
    ids=sum(r["provision_occurrences"] for r in rows); exists=sum(r["provision_exists"] for r in rows)
    clean=[r for r in rows if r["gold"] == 0]
    ratios=[x for r in rows for x in r.get("edit_ratios", [])]
    vals={"parse_rate":div(sum(r["parsed"] for r in rows),n,0.0), "verdict_accuracy":div(sum(r["overall"] == r["gold_overall"] for r in rows),n,0.0), "verdict_macro_f1":macro_f1(verdict_counts(rows)),
      "finding_precision_strict":ps,"finding_recall_strict":rs,"finding_f1_strict":f1(ps,rs),"finding_precision_lenient":pl,"finding_recall_lenient":rl,"finding_f1_lenient":f1(pl,rl),
      "recall_conflict_strict":type_recall["conflict"],"recall_insufficient_strict":type_recall["insufficient_information"],"citation_existence":div(exists,ids,1.0 if n else 0.0),
      "clean_case_false_alarm_rate":div(sum(r["pred"] > 0 for r in clean),len(clean),0.0), "edit_length_ratio":statistics.median(ratios) if ratios else None,
      "invalid_findings":sum(r["invalid_findings"] for r in rows),"errors":sum(r["error"] for r in rows),
      "truncated_rate":div(sum(bool(r.get("truncated")) for r in rows),n,0.0)}
    for name in ("regulatory_violation", "internal_inconsistency"):
        if rows and "gold_type_"+name in rows[0]:
            vals["recall_"+name+"_strict"] = div(sum(r["matched_type_"+name] for r in rows),
                                                 sum(r["gold_type_"+name] for r in rows), 0.0)
    return vals


def aggregate(by_seed):
    out={}
    for metric in [*METRICS, *(k for k in (by_seed[0] if by_seed else {}) if k.startswith("recall_") and k not in METRICS)]:
        values=[x[metric] for x in by_seed if x[metric] is not None]
        out[metric]={"mean":statistics.mean(values) if values else None,"std":statistics.stdev(values) if len(values)>1 else (0.0 if values else None),"per_seed":[x[metric] for x in by_seed]}
    return out


def percentile_ci(values):
    """95% percentile interval of a sorted bootstrap distribution."""
    means=sorted(values)
    def percentile(q):
        pos=(len(means)-1)*q; lo=math.floor(pos); hi=math.ceil(pos)
        return means[lo]+(means[hi]-means[lo])*(pos-lo)
    return [percentile(.025),percentile(.975)]


def bootstrap(deltas, samples, seed):
    """Case-level bootstrap: draw cases with replacement and average their (one-value) deltas."""
    if not deltas: return [0.0, 0.0]
    rng=random.Random(seed); n=len(deltas)
    return percentile_ci([sum(deltas[rng.randrange(n)] for _ in range(n))/n for _ in range(samples)])


# --- Verdict and finding breakdowns ----------------------------------------------------------------------------------
# The slice metrics of ``calculate`` stay as they are; these add the denominators, the false-approval rate, the
# majority-class baseline and the per-case (non-micro) strict F1 the paired bootstrap resamples.
VERDICTS = ("approvable", "insufficient_information", "not_approvable")
PRIMARY_FINDING_METRIC = "strict_f1_case_mean"


def case_strict_f1(row):
    """Strict finding F1 of one case: an answer that does not parse scores 0 (``calculate`` would read its empty
    finding list as a perfect clean answer), a clean case answered clean scores 1."""
    return calculate([row])["finding_f1_strict"] if row.get("parsed") else 0.0


def mean_std(values):
    values=list(values)
    return {"mean":statistics.mean(values) if values else None,
            "std":statistics.stdev(values) if len(values)>1 else (0.0 if values else None),
            "per_seed":values}


def per_verdict(rows):
    """Per verdict: how often it is gold (the recall denominator), how often it is answered (the precision
    denominator), how often the two agree, and the two rates. A rate is None when its denominator is empty."""
    out={}
    for verdict in VERDICTS:
        gold=sum(r["gold_overall"]==verdict for r in rows)
        predicted=sum(r["overall"]==verdict for r in rows)
        correct=sum(r["overall"]==verdict and r["gold_overall"]==verdict for r in rows)
        out[verdict]={"gold":gold,"predicted":predicted,"correct":correct,
                      "recall":div(correct,gold,None),"precision":div(correct,predicted,None)}
    return out


def false_approval(rows):
    """Cases whose gold verdict is not approvable, and how many of them the model answered approvable."""
    gold=sum(r["gold_overall"]!="approvable" for r in rows)
    wrong=sum(r["gold_overall"]!="approvable" and r["overall"]=="approvable" for r in rows)
    return {"gold_not_approvable":gold,"answered_approvable":wrong,"rate":div(wrong,gold,None)}


def zero_finding_approvable(rows):
    """Share of answers that say approvable and cite no finding."""
    count=sum(r["overall"]=="approvable" and r["pred"]==0 for r in rows)
    return {"answers":len(rows),"count":count,"rate":div(count,len(rows),None)}


def majority_class_rows(rows):
    """The score rows a pseudo-model that always answers not_approvable with no findings would have produced:
    scored by the same functions as a real model, so its F1 is computed, not assumed."""
    return [{**r,"overall":"not_approvable","pred":0,"matched_strict":0,"matched_lenient":0,
             **{key:0 for key in r if key.startswith("matched_type_")},"pred_findings":[],
             "parsed":True} for r in rows]


def breakdown(by_seed):
    """The verdict and finding breakdown of one slice, from its rows grouped per seed.

    ``strict_f1_micro`` pools the finding counts (as the slice metrics do); ``strict_f1_case_mean`` is the mean of the
    per-case strict F1s, the measure the paired bootstrap resamples and the primary finding metric. Both are shown per
    seed and as mean/std over seeds. All rates pool the rows of every seed, so their denominators are case x seed rows."""
    per_seed=[seed_rows for seed_rows in by_seed if seed_rows]
    rows=[r for seed_rows in per_seed for r in seed_rows]
    return {"rows":len(rows),"cases":len({r["case_id"] for r in rows}),
            "verdicts":per_verdict(rows),
            "verdict_accuracy":mean_std([div(sum(r["overall"]==r["gold_overall"] for r in seed_rows),len(seed_rows),0.0) for seed_rows in per_seed]),
            "verdict_macro_f1":mean_std([calculate(seed_rows)["verdict_macro_f1"] for seed_rows in per_seed]),
            "false_approval":false_approval(rows),
            "approvable_zero_findings":zero_finding_approvable(rows),
            "strict_f1_micro":mean_std([calculate(seed_rows)["finding_f1_strict"] for seed_rows in per_seed]),
            "strict_f1_case_mean":mean_std([statistics.mean(case_strict_f1(r) for r in seed_rows) for seed_rows in per_seed]),
            "primary_metric":PRIMARY_FINDING_METRIC}


# --- Verdict counts and macro F1 ------------------------------------------------------------------------------------
def verdict_counts(rows):
    """Per verdict class, ``[true positives, false positives, false negatives]``, over the classes that occur.
    A null prediction is an incorrect answer, not a class."""
    classes={r["gold_overall"] for r in rows} | {r["overall"] for r in rows if r["overall"] is not None}
    return {c:[sum(r["overall"]==c and r["gold_overall"]==c for r in rows),
               sum(r["overall"]==c and r["gold_overall"]!=c for r in rows),
               sum(r["overall"]!=c and r["gold_overall"]==c for r in rows)] for c in classes}


def macro_f1(counts):
    """Mean F1 over the classes of ``verdict_counts``."""
    return statistics.mean(div(2*tp,2*tp+fp+fn,0.0) for tp,fp,fn in counts.values()) if counts else 0.0


def macro_f1_of_pairs(counts):
    """Macro F1 of ``{(gold, predicted): count}``; the same classes and the same arithmetic as ``verdict_counts``."""
    classes=sorted({gold for gold,_ in counts} | {pred for _,pred in counts if pred is not None})
    if not classes: return 0.0
    return statistics.mean(div(2*counts.get((c,c),0),
                               2*counts.get((c,c),0)+sum(n for (g,p),n in counts.items() if p==c and g!=c)
                               +sum(n for (g,p),n in counts.items() if g==c and p!=c),0.0) for c in classes)


# --- Clustered bootstrap ---------------------------------------------------------------------------------------------
def cluster_draws(units, samples, seed):
    """``samples`` draws of whole units with replacement, the unit lists a clustered bootstrap resamples.
    Seeded, so the same units always give the same interval."""
    keys=list(units); rng=random.Random(seed); n=len(keys)
    return [[keys[rng.randrange(n)] for _ in range(n)] for _ in range(samples)]


def clustered_ci(totals, draws):
    """95% percentile interval of the pooled mean over drawn units; ``totals`` maps a unit to ``(sum, count)``.
    With one case per unit and one value per case this is the case-level bootstrap."""
    if not draws: return [0.0,0.0]
    pooled=[]
    for draw in draws:
        total=count=0
        for unit in draw:
            total+=totals[unit][0]; count+=totals[unit][1]
        pooled.append(total/count if count else 0.0)
    return percentile_ci(pooled)


def macro_f1_delta_ci(model_counts, baseline_counts, draws):
    """95% percentile interval of the macro-F1 delta (model minus baseline) over draws of whole units;
    ``*_counts`` maps a unit to its ``{(gold, predicted): count}``."""
    if not draws: return [0.0,0.0]
    pooled=[]
    for draw in draws:
        both=[{},{}]
        for unit in draw:
            for side,counts in enumerate((model_counts[unit],baseline_counts[unit])):
                for pair,n in counts.items(): both[side][pair]=both[side].get(pair,0)+n
        pooled.append(macro_f1_of_pairs(both[0])-macro_f1_of_pairs(both[1]))
    return percentile_ci(pooled)
