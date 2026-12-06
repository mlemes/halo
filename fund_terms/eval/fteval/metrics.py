import math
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
    # A null prediction is an incorrect answer, not a fourth verdict class.
    classes = {r["gold_overall"] for r in rows} | {r["overall"] for r in rows if r["overall"] is not None}
    fs=[]
    for c in classes:
        tp=sum(r["overall"] == c and r["gold_overall"] == c for r in rows)
        fp=sum(r["overall"] == c and r["gold_overall"] != c for r in rows)
        fn=sum(r["overall"] != c and r["gold_overall"] == c for r in rows)
        fs.append(div(2*tp,2*tp+fp+fn,0.0))
    type_recall={}
    for t in ("conflict", "insufficient_information"):
        tg=sum(r["gold_type_"+t] for r in rows); tm=sum(r["matched_type_"+t] for r in rows)
        type_recall[t]=div(tm,tg,0.0)
    ids=sum(r["provision_occurrences"] for r in rows); exists=sum(r["provision_exists"] for r in rows)
    clean=[r for r in rows if r["gold"] == 0]
    ratios=[x for r in rows for x in r.get("edit_ratios", [])]
    vals={"parse_rate":div(sum(r["parsed"] for r in rows),n,0.0), "verdict_accuracy":div(sum(r["overall"] == r["gold_overall"] for r in rows),n,0.0), "verdict_macro_f1":statistics.mean(fs) if fs else 0.0,
      "finding_precision_strict":ps,"finding_recall_strict":rs,"finding_f1_strict":f1(ps,rs),"finding_precision_lenient":pl,"finding_recall_lenient":rl,"finding_f1_lenient":f1(pl,rl),
      "recall_conflict_strict":type_recall["conflict"],"recall_insufficient_strict":type_recall["insufficient_information"],"citation_existence":div(exists,ids,1.0 if n else 0.0),
      "clean_case_false_alarm_rate":div(sum(r["pred"] > 0 for r in clean),len(clean),0.0), "edit_length_ratio":statistics.median(ratios) if ratios else None,
      "invalid_findings":sum(r["invalid_findings"] for r in rows),"errors":sum(r["error"] for r in rows),
      "truncated_rate":div(sum(bool(r.get("truncated")) for r in rows),n,0.0)}
    return vals


def aggregate(by_seed):
    out={}
    for metric in METRICS:
        values=[x[metric] for x in by_seed if x[metric] is not None]
        out[metric]={"mean":statistics.mean(values) if values else None,"std":statistics.stdev(values) if len(values)>1 else (0.0 if values else None),"per_seed":[x[metric] for x in by_seed]}
    return out


def bootstrap(deltas, samples, seed):
    import random
    if not deltas: return [0.0, 0.0]
    rng=random.Random(seed); n=len(deltas)
    means=sorted(sum(deltas[rng.randrange(n)] for _ in range(n))/n for _ in range(samples))
    def percentile(q):
        pos=(len(means)-1)*q; lo=math.floor(pos); hi=math.ceil(pos)
        return means[lo]+(means[hi]-means[lo])*(pos-lo)
    return [percentile(.025),percentile(.975)]
