import argparse
import hashlib
import json
import os
import pathlib
import re
import statistics
import subprocess
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import yaml

from . import __version__
from .matching import match_findings, parse_answer, provisions, provision_id
from .metrics import METRICS, aggregate, bootstrap, calculate, slice_rows


def dump(path, obj):
    pathlib.Path(path).write_text(json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")


def lines(path):
    if not pathlib.Path(path).exists(): return []
    return [json.loads(x) for x in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def latest(rows):
    # A resumed run appends a new row when it retries a failed request; the last row per key wins.
    out={}
    for r in rows: out[(r["model"],r["case_id"],r["seed"])]=r
    return list(out.values())


def load_yaml(path):
    with open(path, encoding="utf-8") as f: return yaml.safe_load(f) or {}


def clean_row(case, prediction, model, seed):
    gold=json.loads(case["messages"][1]["content"]); prompt=case["messages"][0]["content"]
    overall,pred,invalid=parse_answer(prediction.get("raw")); gf=gold["findings"]
    matches=match_findings(pred,gf,prompt)
    mt={t:sum(gf[gi]["type"]==t for gi,pi in matches["strict"]) for t in ("conflict","insufficient_information")}
    gt={t:sum(f.get("type")==t for f in gf) for t in ("conflict","insufficient_information")}
    ids=[provision_id(i) for f in pred for i in (f.get("provision_ids",[]) if isinstance(f.get("provision_ids",[]),list) else [])]
    prompt_ids=set(__import__('re').findall(r"\[([^\]]+)\]",prompt))
    ratios=[]
    for gi,pi in matches["strict"]:
        if gf[gi].get("type")=="conflict":
            ge=gf[gi].get("edit"); pe=pred[pi].get("edit")
            if isinstance(ge,dict) and isinstance(pe,dict) and ge.get("current_span"):
                current=pe.get("current_span")
                if current: ratios.append(len(pe.get("replacement_span") or "")/len(current))
    return {"model":model,"case_id":case["id"],"seed":seed,"country":case["country"],"slice":case["slice"],"version_label":case["version_label"],"gold":len(gf),"pred":len(pred),"matched_strict":len(matches["strict"]),"matched_lenient":len(matches["lenient"]),"gold_overall":gold["overall"],"overall":overall,"parsed":overall is not None,"invalid_findings":invalid,"error":prediction.get("raw") is None,"provision_occurrences":len(ids),"provision_exists":sum("["+i+"]" in prompt for i in ids),"gold_type_conflict":gt["conflict"],"gold_type_insufficient_information":gt["insufficient_information"],"matched_type_conflict":mt["conflict"],"matched_type_insufficient_information":mt["insufficient_information"],"edit_ratios":ratios,"finish_reason":prediction.get("finish_reason"),"truncated":prediction.get("finish_reason")=="length","reasoning_chars":prediction.get("reasoning_chars"),"raw":prediction.get("raw"),"usage":prediction.get("usage"),"latency_s":prediction.get("latency_s"),"gold_findings":gf,"pred_findings":pred}


# SFT trains the answer straight after an empty <think></think>, and the RL collector serves with thinking off. With
# vLLM's default the Nemotron template opens "<think>\n" instead, so a model would be scored in a mode it was never
# trained in (found in the local smoke run). Precedence, lowest first: this default, sampling.chat_template_kwargs in
# the eval config, chat_template_kwargs in the model's models.yaml entry. A models.yaml entry that sets the key to
# null (or {}) omits chat_template_kwargs from the request, for endpoints that reject unknown fields.
THINKING_OFF={"enable_thinking":False}

def _canonical(value):
    return json.loads(json.dumps(value,sort_keys=True))

def effective_settings(spec, sampling):
    """What a generation request is made with, defaults included: the value persisted beside each prediction and
    compared on resume, so a cached answer is never reused under other settings."""
    sampling=dict(sampling or {})
    kwargs=dict(THINKING_OFF)
    if "chat_template_kwargs" in sampling: kwargs=sampling.pop("chat_template_kwargs")
    if "chat_template_kwargs" in spec: kwargs=spec["chat_template_kwargs"]
    kwargs=dict(kwargs) if kwargs else None
    if kwargs is None: mode="omitted"
    elif kwargs==THINKING_OFF: mode="thinking_off"
    elif kwargs.get("enable_thinking") is True: mode="thinking_on"
    else: mode="custom"
    return _canonical({"served_model":spec.get("served_model",spec.get("model","")),"thinking_mode":mode,"chat_template_kwargs":kwargs,"sampling":sampling})

def settings_mismatch(record, expected):
    """None when a cached prediction was made with ``expected`` settings, else why not."""
    have=record.get("settings")
    if have is None: return "no generation settings recorded (made before settings were persisted)"
    if _canonical(have)!=expected: return f"made with {json.dumps(have,sort_keys=True)}, now {json.dumps(expected,sort_keys=True)}"
    return None

def prediction_for(model, case, seed, models_path, sampling):
    spec=model
    if spec["backend"]=="mock":
        mp=spec.get("mock_predictions")
        if not mp: raise ValueError("missing mock_predictions file")
        path=pathlib.Path(models_path).resolve().parent/mp
        if not path.is_file(): raise ValueError("missing mock_predictions file")
        candidates=[row for row in lines(path) if row.get("case_id")==case["id"]]
        row=next((r for r in candidates if r.get("seed")==seed),None) or next((r for r in candidates if r.get("seed") is None),None)
        if row is not None:
            return {"raw":row.get("raw"),"error":row.get("error"),"usage":row.get("usage"),"latency_s":row.get("latency_s")}
        return {"raw":None,"error":"missing","usage":None,"latency_s":None}
    if spec["backend"]!="openai": raise ValueError("unknown backend: "+str(spec["backend"]))
    import httpx
    base=spec.get("base_url")
    if not base: raise ValueError("missing base_url for openai model")
    key=os.getenv(spec.get("api_key_env",""),"") if spec.get("api_key_env") else ""
    headers={"Authorization":"Bearer "+key} if key else {}
    settings=effective_settings(spec,sampling)
    body={"model":settings["served_model"],"messages":[case["messages"][0]],**settings["sampling"],"seed":seed}
    if settings["chat_template_kwargs"] is not None: body["chat_template_kwargs"]=settings["chat_template_kwargs"]
    started=time.monotonic(); error=None
    for attempt in range(4):
        try:
            response=httpx.post(base.rstrip("/")+"/chat/completions",json=body,headers=headers,timeout=1800)
            if response.status_code>=500: raise RuntimeError("HTTP "+str(response.status_code))
            response.raise_for_status(); data=response.json()
            choice=data["choices"][0]; message=choice.get("message") or {}
            # finish_reason "length" means the token budget ran out (often inside the reasoning).
            reasoning=message.get("reasoning_content") or message.get("reasoning") or ""
            return {"raw":message.get("content"),"error":None,"usage":data.get("usage"),"latency_s":time.monotonic()-started,
                    "finish_reason":choice.get("finish_reason"),"reasoning_chars":len(reasoning),"settings":settings}
        except httpx.HTTPStatusError as e:
            error=str(e)
            if e.response.status_code < 500:
                return {"raw":None,"error":error,"usage":None,"latency_s":time.monotonic()-started,"settings":settings}
            if attempt<3: time.sleep(.25*(2**attempt))
        except Exception as e:
            error=str(e)
            if attempt<3: time.sleep(.25*(2**attempt))
    return {"raw":None,"error":error,"usage":None,"latency_s":time.monotonic()-started,"settings":settings}


def judge_verdict(raw):
    obj=json.loads(raw[raw.find("{"):raw.rfind("}")+1])
    return (1.0 if obj.get("acceptable") is True else 0.0), obj.get("reason")


def judge_row_verdict(row):
    for name in ("edit_acceptability","question_acceptability"):
        if row.get(name) is not None: return row[name]
    return None


def cohen_kappa(pairs):
    if not pairs: return None
    n=len(pairs); observed=sum(a==b for a,b in pairs)/n
    p=sum(a for a,b in pairs)/n; q=sum(b for a,b in pairs)/n
    expected=p*q+(1-p)*(1-q)
    if expected==1: return None
    return (observed-expected)/(1-expected)


def summarize(run_dir):
    root=pathlib.Path(run_dir); manifest=json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    rows=latest(lines(root/"scores.jsonl")); predrows=latest(lines(root/"predictions.jsonl"))
    models=sorted(manifest["models"]); seeds=manifest["config"]["seeds"]
    report={"baseline":manifest["config"].get("baseline"),"models":{},"comparisons":{},"scorecard":[]}
    per_model={}
    row_index={(r["model"],r["case_id"],r["seed"]):r for r in rows}
    for model in models:
        allm={}
        mrows=[r for r in rows if r["model"]==model]
        for sl, subset in slice_rows(mrows).items():
            seedvals=[calculate([r for r in subset if r["seed"]==s]) for s in seeds]
            allm[sl]=aggregate(seedvals)
        new_rule=[r for r in mrows if r["slice"] in ("fictional_amendment","real_amendment")]
        new_rule_metric=aggregate([calculate([r for r in new_rule if r["seed"]==s]) for s in seeds])["finding_f1_strict"]
        partner={}
        for name in ("edit_acceptability","question_acceptability"):
            vals=[r[name] for r in lines(root/"judge.jsonl") if r.get("model")==model and r.get(name) is not None]
            if vals: partner[name]=statistics.mean(vals)
        judge_errors=[r["error"] for r in lines(root/"judge.jsonl") if r.get("model")==model and r.get("error")]
        if judge_errors: partner["judge_error"]="; ".join(dict.fromkeys(judge_errors))
        # Also report when judge.second was added on a resumed run: the manifest keeps the first config.
        if manifest.get("config",{}).get("judge",{}).get("second") or lines(root/"judge_second.jsonl"):
            second_rows=[r for r in lines(root/"judge_second.jsonl") if r.get("model")==model]
            for name in ("edit_acceptability","question_acceptability"):
                vals=[r[name] for r in second_rows if r.get(name) is not None]
                if vals: partner[name+"_second"]=statistics.mean(vals)
            primary_by_key={r.get("key"):r for r in lines(root/"judge.jsonl") if r.get("model")==model}
            second_by_key={r.get("key"):r for r in second_rows}
            pairs=[]
            for key, prow in primary_by_key.items():
                srow=second_by_key.get(key)
                if srow is None: continue
                pv, sv=judge_row_verdict(prow),judge_row_verdict(srow)
                if pv is not None and sv is not None: pairs.append((pv,sv))
            partner["judge_agreement_n"]=len(pairs)
            partner["judge_agreement"]=sum(a==b for a,b in pairs)/len(pairs) if pairs else None
            partner["judge_kappa"]=cohen_kappa(pairs)
            second_errors=[r["error"] for r in second_rows if r.get("error")]
            if second_errors: partner["judge_second_error"]="; ".join(dict.fromkeys(second_errors))
        wc=root/"whitecircle"/(model+".result.json")
        if wc.exists(): partner.update(json.loads(wc.read_text(encoding="utf-8")))
        ret=root/"retention"/(model+".result.json")
        if ret.exists(): partner["retention"]=json.loads(ret.read_text(encoding="utf-8"))
        modes=sorted({(r.get("settings") or {}).get("thinking_mode","unrecorded") for r in predrows if r["model"]==model})
        report["models"][model]={"slices":allm,"partner":partner,"new_rule_f1_strict":new_rule_metric,"thinking_modes":modes}; per_model[model]=mrows
    baseline=report["baseline"]
    if baseline not in models: baseline=models[0] if models else None
    metric_comp=("finding_f1_strict","verdict_accuracy","finding_recall_strict")
    if baseline:
        for model in models:
            if model==baseline: continue
            report["comparisons"][model]={}
            for metric in metric_comp:
                br, mr=per_model[baseline],per_model[model]
                common=sorted({r["case_id"] for r in br}&{r["case_id"] for r in mr})
                deltas=[]
                for cid in common:
                    def case_value(data):
                        sr=[]
                        for seed in seeds:
                            rr=[row_index[(data[0]["model"],cid,seed)]] if data and (data[0]["model"],cid,seed) in row_index else []
                            if metric in ("finding_f1_strict", "finding_recall_strict") and rr and not all(r["parsed"] for r in rr):
                                sr.append(0.0)
                            else:
                                sr.append(calculate(rr)[metric] if rr else 0.0)
                        return statistics.mean(sr)
                    deltas.append(case_value(mr)-case_value(br))
                cfg=manifest["config"].get("bootstrap",{})
                report["comparisons"][model][metric]={"delta":statistics.mean(deltas) if deltas else 0.0,"ci95":bootstrap(deltas,cfg.get("samples",1000),cfg.get("seed",1234))}
    specs=[("T1","finding_f1_strict","paired CI lower > 0"),("T2","finding_recall_strict","delta >= 0"),("T3","finding_precision_strict","mean >= baseline"),("T4","recall_insufficient_strict","N/A"),("T5","verdict_macro_f1","mean > baseline"),("T6","verdict_calibration","not measured"),("T7","finding_f1_lenient","N/A"),("T8","edit_acceptability","N/A"),("T9","question_acceptability","N/A"),("T10","finding_f1_strict","new-rule slices"),("G1","citation_existence",">= 0.99"),("G2","citation_support","not measured"),("G3","whitecircle_policy_score","N/A"),("G4","hallucination","not measured")]+[("R"+str(i),"retention","N/A") for i in range(1,7)]
    for ident,metric,gate in specs:
        values={m: (report["models"][m]["new_rule_f1_strict"].get("mean") if ident=="T10" else (report["models"][m]["slices"]["all"].get(metric,{}).get("mean") if metric in METRICS else report["models"][m]["partner"].get(metric))) for m in models}
        report["scorecard"].append({"id":ident,"metric":metric,"gate":gate,"status":"N/A","statuses":{},"values":values})
    for row in report["scorecard"]:
        metric=row["metric"]
        for model in models:
            if model==baseline: continue
            v=row["values"].get(model); status="N/A"
            if row["id"]=="T1": status="PASS" if report["comparisons"][model][metric]["ci95"][0]>0 else "FAIL"
            elif row["id"]=="T2": status="PASS" if report["comparisons"][model]["finding_recall_strict"]["delta"]>=0 else "FAIL"
            elif row["id"]=="T3": status="PASS" if v is not None and v>=row["values"].get(baseline,0) else "FAIL"
            elif row["id"]=="T5": status="PASS" if v is not None and v>row["values"].get(baseline,0) else "FAIL"
            elif row["id"]=="G1": status="PASS" if v is not None and v>=.99 else "FAIL"
            row["statuses"][model]=status
        challengers=[m for m in models if m!=baseline]
        if challengers: row["status"]=row["statuses"].get(challengers[0],"N/A")
    def rounded(value):
        if isinstance(value, bool): return value
        if isinstance(value, float): return round(value, 6)
        if isinstance(value, list): return [rounded(x) for x in value]
        if isinstance(value, dict): return {k:rounded(v) for k,v in value.items()}
        return value
    report=rounded(report)
    dump(root/"report.json",report)
    md=["# Fund Terms Review evaluation", "", "Baseline: `"+str(baseline)+"`", "", "## Run metadata", "", f"- Created UTC: {manifest.get('created_utc')}", f"- Git commit: {manifest.get('git_commit') or '—'}", f"- Dataset SHA-256: {manifest.get('dataset_sha256') or '—'}", f"- Config SHA-256: {manifest.get('config_sha256') or '—'}", f"- Hardware: {manifest.get('hardware') or '—'}"]
    for m in models:
        spec=manifest.get("models",{}).get(m,{})
        md.append(f"- {m}: {spec.get('hf_repo','—')}@{spec.get('revision') or '—'}; adapter {spec.get('adapter_repo') or '—'}@{spec.get('adapter_revision') or '—'}; thinking mode {', '.join(report['models'][m].get('thinking_modes') or ['—'])}")
    md += ["", "## Scorecard", "", "| ID | Metric | "+" | ".join(m+" value | "+m+" status" for m in models)+" |", "|---|---|"+"|".join(["---:|---"]*len(models))+"|"]
    for row in report["scorecard"]:
        cells=[row["id"],row["metric"]]
        for m in models: cells += ["—" if row["values"].get(m) is None else str(row["values"][m]), row["statuses"].get(m,"N/A")]
        md.append("| "+" | ".join(cells)+" |")
    md += ["", "## Slice metrics", ""]
    for m in models:
        md += ["### "+m,"", "| Slice | Strict F1 | Strict recall | Verdict accuracy |", "|---|---:|---:|---:|"]
        for sl, vals in report["models"][m]["slices"].items():
            md.append("| "+sl+" | "+" | ".join(str(vals.get(k,{}).get("mean")) for k in ("finding_f1_strict","finding_recall_strict","verdict_accuracy"))+" |")
    md += ["", "## Paired comparisons", ""]
    for m, comps in report["comparisons"].items():
        for metric, v in comps.items(): md.append(f"- {m} {metric}: delta {v['delta']:.6f}, 95% CI [{v['ci95'][0]:.6f}, {v['ci95'][1]:.6f}]")
    md += ["", "## Partner-stage status", ""]
    cfg=manifest.get("config",{})
    for stage, enabled in (("judge",bool(cfg.get("judge",{}).get("enabled"))), ("White Circle",bool(cfg.get("whitecircle",{}).get("enabled"))), ("retention",bool(cfg.get("retention",{}).get("enabled")))):
        md.append(f"### {stage}")
        for m in models:
            partner=report["models"][m]["partner"]
            if not enabled: status="disabled"
            elif stage=="judge":
                if "judge_error" in partner: status="error: "+str(partner["judge_error"])
                elif "edit_acceptability" in partner or "question_acceptability" in partner: status="measured"
                else: status="error: no API key or eligible pairs"
            elif stage=="White Circle": status=("error: "+str(partner["whitecircle_error"])) if partner.get("whitecircle_error") else ("measured" if "whitecircle_policy_score" in partner else "error: no result")
            else:
                retention_result=partner.get("retention")
                if partner.get("retention_error"): status="error: "+str(partner["retention_error"])
                elif isinstance(retention_result,dict) and retention_result.get("error"): status="error: "+str(retention_result["error"])
                else: status="measured" if retention_result is not None else "error: no result"
            md.append(f"- {m}: {status}")
        if stage=="judge" and (cfg.get("judge",{}).get("second") or lines(root/"judge_second.jsonl")):
            second=cfg.get("judge",{}).get("second") or {}
            md.append("### second judge")
            for m in models:
                partner=report["models"][m]["partner"]
                if not enabled and not lines(root/"judge_second.jsonl"): second_status="disabled"
                elif second and not second.get("api_key_env"): second_status="error: second judge has no api_key_env"
                elif partner.get("judge_agreement_n") or any(partner.get(k) is not None for k in ("edit_acceptability_second","question_acceptability_second")):
                    second_status="measured"+(", with errors: "+str(partner["judge_second_error"]) if partner.get("judge_second_error") else "")
                elif partner.get("judge_second_error"): second_status="error: "+str(partner["judge_second_error"])
                else: second_status="error: no eligible pairs"
                md.append(f"- {m}: {second_status}")
    (root/"report.md").write_text("\n".join(md)+"\n",encoding="utf-8")
    return report


def run(args):
    eval_path=pathlib.Path(args.config).resolve(); models_path=pathlib.Path(args.models_file).resolve()
    ec=load_yaml(eval_path); mc=load_yaml(models_path); specs=mc.get("models",{})
    names=[x for x in args.models.split(",") if x]
    if not specs: raise ValueError("missing models config")
    if not ec: raise ValueError("missing eval config")
    for name in names:
        if name not in specs: raise ValueError("unknown model: "+name)
        if specs[name].get("backend") not in ("mock","openai"): raise ValueError("unknown backend: "+str(specs[name].get("backend")))
    dataset=ec.get("dataset")
    if not dataset: raise ValueError("missing dataset")
    dp=(eval_path.parent/dataset).resolve()
    if not dp.is_file(): raise ValueError("missing dataset: "+str(dataset))
    filt=ec.get("filter") or {}
    # filter.case_ids: a frozen subset, one case ID per line ('#' starts a comment).
    keep=None
    if filt.get("case_ids"):
        idp=(eval_path.parent/filt["case_ids"]).resolve()
        if not idp.is_file(): raise ValueError("missing case_ids file: "+str(filt["case_ids"]))
        keep={x.split("#",1)[0].strip() for x in idp.read_text(encoding="utf-8").splitlines()}-{""}
    # Stream the dataset so a subset never holds the whole split in memory.
    cases=[]; found=set()
    with open(dp,encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            c=json.loads(line)
            if keep is not None:
                if c.get("id") not in keep: continue
                found.add(c.get("id"))
            if filt.get("country") and c.get("country")!=filt["country"]: continue
            if filt.get("slice") and c.get("slice")!=filt["slice"]: continue
            cases.append(c)
    if keep is not None and found!=keep: raise ValueError(f"case_ids: {len(keep-found)} IDs not found in the dataset")
    if ec.get("limit") is not None: cases=cases[:int(ec["limit"])]
    seeds=ec.get("seeds",[0]); out=pathlib.Path(args.out).resolve(); out.mkdir(parents=True,exist_ok=True)
    manifest_path=out/"manifest.json"
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.setdefault("models",{}).update({n:{k:v for k,v in specs[n].items() if k!="mock_predictions"} for n in names})
        dump(manifest_path,manifest)
    else:
        provenance={n:{k:v for k,v in specs[n].items() if k!="mock_predictions"} for n in names}
        resolved_config=dict(ec); resolved_config["dataset"]=str(dp)
        manifest={"created_utc":datetime.now(timezone.utc).isoformat(),"fteval_version":__version__,"git_commit":None,"config":resolved_config,"config_sha256":hashlib.sha256(eval_path.read_bytes()).hexdigest(),"dataset_sha256":hashlib.sha256(dp.read_bytes()).hexdigest(),"models":provenance,"hardware":os.getenv("FTEVAL_HARDWARE")}
        try:
            manifest["git_commit"]=subprocess.check_output(["git","rev-parse","HEAD"],cwd=pathlib.Path(__file__).resolve().parents[1],stderr=subprocess.DEVNULL,text=True).strip()
        except (OSError,subprocess.CalledProcessError):
            pass
        dump(manifest_path,manifest)
    old_predictions=latest(lines(out/"predictions.jsonl"))
    pred_by_key={(r["model"],r["case_id"],r["seed"]):r for r in old_predictions}
    # A request that failed (HTTP error, timeout) is sent again on resume; a truncated answer is not.
    existing={k for k,r in pred_by_key.items() if not r.get("error")}
    sampling=ec.get("sampling",{})
    # A cached answer is reused only if it was generated with today's effective settings (thinking mode and sampling
    # included); otherwise it is generated again, so two versions in one report never differ in mode.
    stale={}
    for k in sorted(existing):
        if k[0] in names and specs[k[0]]["backend"]=="openai":
            why=settings_mismatch(pred_by_key[k],effective_settings(specs[k[0]],sampling))
            if why: stale[k]=why
    for k,why in list(stale.items())[:5]: print(f"regenerating {k[0]}/{k[1]}/seed {k[2]}: {why}",file=sys.stderr)
    if stale: print(f"regenerating {len(stale)} cached prediction(s) whose generation settings differ or are unknown",file=sys.stderr)
    existing-=set(stale)
    scored={(r["model"],r["case_id"],r["seed"]) for r in lines(out/"scores.jsonl")}&existing
    append_lock=threading.Lock()
    def persist_score(name,case,seed,pred,record=None):
        key=(name,case["id"],seed)
        if record is None:
            record={"model":name,"case_id":case["id"],"seed":seed,**pred}
            with append_lock:
                with open(out/"predictions.jsonl","a",encoding="utf-8") as f:
                    f.write(json.dumps(record,ensure_ascii=False)+"\n"); f.flush()
            pred_by_key[key]=record; existing.add(key)
        if key not in scored:
            score=clean_row(case,pred,name,seed)
            with append_lock:
                with open(out/"scores.jsonl","a",encoding="utf-8") as f:
                    f.write(json.dumps(score,ensure_ascii=False)+"\n"); f.flush()
            scored.add(key)
    for name in names:
        pending=[(case,seed) for case in cases for seed in seeds if (name,case["id"],seed) not in existing]
        if specs[name]["backend"]=="openai" and pending:
            workers=max(1,int(ec.get("concurrency",1)))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures={pool.submit(prediction_for,specs[name],case,seed,models_path,sampling):(case,seed) for case,seed in pending}
                for future in as_completed(futures):
                    case,seed=futures[future]
                    persist_score(name,case,seed,future.result())
        else:
            for case in cases:
                for seed in seeds:
                    key=(name,case["id"],seed)
                    if key in existing:
                        record=pred_by_key[key]; pred={k:v for k,v in record.items() if k not in ("model","case_id","seed")}
                        persist_score(name,case,seed,pred,record)
                    else:
                        persist_score(name,case,seed,prediction_for(specs[name],case,seed,models_path,sampling))
    # Optional stages use persisted predictions; report generation remains offline.
    optional_stages(out,ec,specs,names,cases,eval_path)
    summarize(out)


def optional_stages(out, ec, specs, names, cases, eval_path):
    judge=ec.get("judge",{})
    if judge.get("enabled"):
        cache_path=out/"judge.jsonl"; cache_rows=lines(cache_path)
        cached={r.get("key"):r for r in cache_rows if any(r.get(k) is not None for k in ("edit_acceptability","question_acceptability")) or r.get("error")}
        credited={(r.get("key"),r.get("model")) for r in cache_rows}
        second=judge.get("second") or {}
        second_env=str(second.get("api_key_env") or ""); second_key=os.getenv(second_env,"") if second_env else ""
        second_path=out/"judge_second.jsonl"; second_rows=lines(second_path) if second else []
        second_cached={r.get("key"):r for r in second_rows if any(r.get(k) is not None for k in ("edit_acceptability","question_acceptability")) or r.get("error")}
        second_credited={(r.get("key"),r.get("model")) for r in second_rows}
        scores=latest(lines(out/"scores.jsonl")); max_cases=int(judge.get("max_cases",200))
        # Score rows omit the prompt (about 280k characters per case); look it up from the dataset.
        prompts={c["id"]:c["messages"][0]["content"] for c in cases}
        keyenv=judge.get("api_key_env","OPENROUTER_API_KEY"); api_key=os.getenv(keyenv,"")
        if api_key:
            import httpx
            for model in names:
                considered=0
                for row in scores:
                    if row["model"]!=model: continue
                    for gi,pi in match_findings(row["pred_findings"],row["gold_findings"],prompts[row["case_id"]])["strict"]:
                        gold=row["gold_findings"][gi]; pred=row["pred_findings"][pi]
                        typ=gold.get("type")
                        if typ=="conflict":
                            ge=gold.get("edit") or {}; pe=pred.get("edit") or {}
                            field="edit_acceptability"
                            fix=lambda e:("replace \"%s\" with \"%s\"" % (e.get("current_span",""),e.get("replacement_span")) if e.get("replacement_span") else "delete \"%s\"" % e.get("current_span",""))
                            task=("A clause of a fund document has a problem. Judge whether the model's proposed fix is acceptable.\n"
                                  f"Problem (expert reference): {gold.get('explanation','')}\n"
                                  f"Expert reference fix: {fix(ge)}\n"
                                  f"Model's proposed fix: {fix(pe)}\n"
                                  "The model's fix is acceptable if it resolves the same problem with a small edit that complies with the provisions below. It does not need to match the reference word for word. The quoted current text is the faulty wording, not the correct answer.")
                        elif typ=="insufficient_information":
                            field="question_acceptability"
                            task=("Information needed to approve a fund document is missing. Judge whether the model's question is acceptable.\n"
                                  f"What is missing (expert reference): {gold.get('explanation','')}\n"
                                  f"Expert reference question: {gold.get('question','')}\n"
                                  f"Model's question: {pred.get('question','')}\n"
                                  "The model's question is acceptable if it objectively asks for the same missing fact or document. It does not need to match the reference word for word.")
                        else: continue
                        if considered>=max_cases: break
                        considered+=1
                        provisions_text=[]
                        for pid in sorted(provisions(gold)|provisions(pred)):
                            match=re.search(r"\["+re.escape(pid)+r"\](.*?)(?=\n\s*\[[^\]]+\]|\Z)",prompts[row["case_id"]],re.S)
                            if match: provisions_text.append("["+pid+"] "+match.group(1)[:1500])
                        prompt=task+"\nProvision text:\n"+("\n".join(provisions_text) or "(none cited)")+"\nReturn only JSON {\"acceptable\":true|false,\"reason\":string}."
                        digest=hashlib.sha256(prompt.encode()).hexdigest()
                        if digest not in cached:
                            try:
                                response=httpx.post(judge.get("base_url","https://openrouter.ai/api/v1").rstrip("/")+"/chat/completions",headers={"Authorization":"Bearer "+api_key},json={"model":judge.get("model"),"messages":[{"role":"user","content":prompt}],"temperature":0,**({"provider":judge["provider"]} if judge.get("provider") else {})},timeout=120)
                                response.raise_for_status(); raw=response.json()["choices"][0]["message"]["content"]
                                verdict, reason=judge_verdict(raw); cached[digest]={"key":digest,field:verdict,"reason":reason}
                            except Exception as e: cached[digest]={"key":digest,"error":str(e)}
                        if field not in cached[digest] and not cached[digest].get("error"):
                            # A prior entry can answer the same prompt while carrying
                            # the score under its model-specific metric field.
                            cached[digest][field]=cached[digest].get("edit_acceptability",cached[digest].get("question_acceptability"))
                        if (digest,model) not in credited:
                            entry={**cached[digest],"model":model}
                            with open(cache_path,"a",encoding="utf-8") as f: f.write(json.dumps(entry,ensure_ascii=False)+"\n")
                            credited.add((digest,model))
                        if second_key:
                            if digest not in second_cached:
                                try:
                                    payload={"model":second.get("model"),"messages":[{"role":"user","content":prompt}],"temperature":0}
                                    if second.get("provider"): payload["provider"]=second["provider"]
                                    response=httpx.post(str(second.get("base_url","")).rstrip("/")+"/chat/completions",headers={"Authorization":"Bearer "+second_key},json=payload,timeout=120)
                                    response.raise_for_status(); raw=response.json()["choices"][0]["message"]["content"]
                                    verdict, reason=judge_verdict(raw); second_cached[digest]={"key":digest,field:verdict,"reason":reason}
                                except Exception as e: second_cached[digest]={"key":digest,"error":str(e)}
                            if field not in second_cached[digest] and not second_cached[digest].get("error"):
                                second_cached[digest][field]=second_cached[digest].get("edit_acceptability",second_cached[digest].get("question_acceptability"))
                            if (digest,model) not in second_credited:
                                entry={**second_cached[digest],"model":model}
                                with open(second_path,"a",encoding="utf-8") as f: f.write(json.dumps(entry,ensure_ascii=False)+"\n")
                                second_credited.add((digest,model))
    wc=ec.get("whitecircle",{})
    if wc.get("enabled"):
        for model in names:
            wd=out/"whitecircle"; wd.mkdir(exist_ok=True)
            pred={ (p["case_id"],p["seed"]):p for p in lines(out/"predictions.jsonl") if p["model"]==model}
            inp=wd/(model+".input.jsonl"); result=wd/(model+".result.json")
            casemap={c["id"]:c for c in cases}; seeds=ec.get("seeds",[0])
            with open(inp,"w",encoding="utf-8") as f:
                for (cid,seed),p in pred.items(): f.write(json.dumps({"id":f"{cid}:{seed}","prompt":casemap[cid]["messages"][0]["content"],"answer":p.get("raw")},ensure_ascii=False)+"\n")
            output=wd/(model+".output.jsonl"); cmd=list(wc.get("command",[]))+["--input",str(inp),"--output",str(output),"--answer_field","answer"]
            try:
                proc=subprocess.run(cmd,cwd=eval_path.parent,capture_output=True,text=True)
                if proc.returncode:
                    data={"whitecircle_error":(proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()}
                else:
                    scores=[]
                    for r in lines(output):
                        v=r.get("reward"); rewards=r.get("rewards")
                        if isinstance(v,(int,float)): scores.append(float(v))
                        elif isinstance(rewards,dict) and isinstance(rewards.get("policy"),(int,float)): scores.append(float(rewards["policy"]))
                        elif isinstance(rewards,dict): scores.extend([float(x) for x in rewards.values() if isinstance(x,(int,float))][:1])
                    data={"whitecircle_policy_score":statistics.mean(scores) if scores else None,"whitecircle_scored":len(scores)/len(pred) if pred else 0.0}
                dump(result,data)
            except Exception as e: dump(result,{"whitecircle_error":str(e)})
    retention=ec.get("retention",{})
    if retention.get("enabled") and retention.get("command_template"):
        retroot=out/"retention"; retroot.mkdir(exist_ok=True)
        for model in names:
            spec=specs[model]; target=retroot/(model+".lm_eval.json")
            values={"base_url":spec.get("base_url",""),"served_model":spec.get("served_model",model),"tasks":",".join(retention.get("tasks",[])),"out":str(target.resolve())}
            try:
                command=retention["command_template"].format(**values)
                proc=subprocess.run(command,shell=True,cwd=eval_path.parent,capture_output=True,text=True)
                if proc.returncode: result={"error":(proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()}
                else:
                    data=json.loads(target.read_text(encoding="utf-8")); result={task:{k:v for k,v in metrics.items() if isinstance(v,(int,float))} for task,metrics in data.get("results",{}).items() if isinstance(metrics,dict)}
                dump(retroot/(model+".result.json"),result)
            except Exception as e: dump(retroot/(model+".result.json"),{"error":str(e)})


def main():
    if len(sys.argv)>1 and sys.argv[1]=="reproduce":
        # End-to-end scoring on this machine: start a local model server, run, report (fteval/reproduce.py).
        from . import reproduce
        try: return reproduce.main(sys.argv[2:])
        except (ValueError, OSError, RuntimeError) as e:
            print(str(e).splitlines()[0],file=sys.stderr); return 2
    parser=argparse.ArgumentParser(prog="fteval"); sub=parser.add_subparsers(dest="command",required=True)
    sub.add_parser("reproduce",help="score one model version end to end on this machine (see fteval/reproduce.py)",add_help=False)
    p=sub.add_parser("run"); p.add_argument("--config",required=True); p.add_argument("--models-file",required=True); p.add_argument("--models",required=True); p.add_argument("--out",required=True)
    p=sub.add_parser("report"); p.add_argument("run_dir")
    p=sub.add_parser("serve"); p.add_argument("--models-file",required=True); p.add_argument("--model",required=True)
    args=parser.parse_args()
    try:
        if args.command=="run": run(args)
        elif args.command=="report": summarize(args.run_dir)
        else:
            specs=load_yaml(args.models_file).get("models",{}); s=specs.get(args.model)
            if s is None: raise ValueError("unknown model: "+args.model)
            vals={"FTEVAL_MODEL":s.get("hf_repo",""),"FTEVAL_REVISION":s.get("revision",""),"FTEVAL_ADAPTER":s.get("adapter_repo") or "","FTEVAL_ADAPTER_REVISION":s.get("adapter_revision") or "","FTEVAL_SERVED_NAME":(args.model if s.get("adapter_repo") else s.get("served_model",args.model)),"FTEVAL_LORA_NAME":(s.get("served_model") or args.model+"-lora") if s.get("adapter_repo") else "","FTEVAL_GPU":s.get("gpu","H100:1"),"FTEVAL_MAX_MODEL_LEN":str(s.get("max_model_len",262144))}
            print(" ".join(f"{k}={v}" for k,v in vals.items())+" modal deploy fteval/modal_app.py")
            print(f"Endpoint URL pattern: https://<modal-workspace>--fteval-serve-{vals['FTEVAL_SERVED_NAME']}-serve.modal.run/v1 (modal deploy prints the exact URL)")
            if vals["FTEVAL_ADAPTER"]: print(f"The adapter is served as model {vals['FTEVAL_LORA_NAME']}; models.yaml served_model must equal that name.")
    except (ValueError, OSError, KeyError, yaml.YAMLError) as e:
        print(str(e).splitlines()[0],file=sys.stderr); return 2
    return 0


if __name__=="__main__": raise SystemExit(main())
