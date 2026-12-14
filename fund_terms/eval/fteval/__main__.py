import argparse
import hashlib
import itertools
import json
import math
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
from .matching import AUDITED_DEFECTS, DEFECTS, match_findings, parse_answer, provisions, provision_id
from .metrics import (METRICS, PRIMARY_FINDING_METRIC, aggregate, bootstrap, breakdown, calculate, case_strict_f1,
                      cluster_draws, clustered_ci, macro_f1_delta_ci, macro_f1_of_pairs, majority_class_rows, mean_std,
                      slice_rows)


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


def clean_row(case, prediction, model, seed, *, audited=False):
    gold=json.loads(case["messages"][1]["content"]); prompt=case["messages"][0]["content"]
    overall,pred,invalid=parse_answer(prediction.get("raw"), audited=audited)
    gf=gold["findings"]
    matches=match_findings(pred,gf,prompt)
    mt={t:sum(gf[gi]["type"]==t for gi,pi in matches["strict"]) for t in (*DEFECTS,"insufficient_information")}
    gt={t:sum(f.get("type")==t for f in gf) for t in (*DEFECTS,"insufficient_information")}
    extras = {}
    if audited:
        for prefix, counts in (("gold", gt), ("matched", mt)):
            counts["conflict"] = sum(counts[t] for t in AUDITED_DEFECTS)
            extras.update({f"{prefix}_type_{t}": counts[t] for t in AUDITED_DEFECTS})
    ids=[provision_id(i) for f in pred for i in (f.get("provision_ids",[]) if isinstance(f.get("provision_ids",[]),list) else [])]
    prompt_ids=set(__import__('re').findall(r"\[([^\]]+)\]",prompt))
    ratios=[]
    for gi,pi in matches["strict"]:
        if gf[gi].get("type") in DEFECTS:
            ge=gf[gi].get("edit"); pe=pred[pi].get("edit")
            if isinstance(ge,dict) and isinstance(pe,dict) and ge.get("current_span"):
                current=pe.get("current_span")
                if isinstance(current,str) and current and isinstance(pe.get("replacement_span"),str):
                    ratios.append(len(pe["replacement_span"])/len(current))
    return {"model":model,"case_id":case["id"],"seed":seed,"country":case["country"],"slice":case["slice"],"version_label":case["version_label"],"gold":len(gf),"pred":len(pred),"matched_strict":len(matches["strict"]),"matched_lenient":len(matches["lenient"]),"gold_overall":gold["overall"],"overall":overall,"parsed":overall is not None,"invalid_findings":invalid,"error":prediction.get("raw") is None,"provision_occurrences":len(ids),"provision_exists":sum("["+i+"]" in prompt for i in ids),"gold_type_conflict":gt["conflict"],"gold_type_insufficient_information":gt["insufficient_information"],"matched_type_conflict":mt["conflict"],"matched_type_insufficient_information":mt["insufficient_information"],"edit_ratios":ratios,"finish_reason":prediction.get("finish_reason"),"truncated":prediction.get("finish_reason")=="length","reasoning_chars":prediction.get("reasoning_chars"),"raw":prediction.get("raw"),"usage":prediction.get("usage"),"latency_s":prediction.get("latency_s"),"gold_findings":gf,"pred_findings":pred,**extras}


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
    # The request seed is the case seed (it follows sampling in the body), so a sampling.seed never reaches the server.
    sampling.pop("seed",None)
    kwargs=dict(THINKING_OFF)
    if "chat_template_kwargs" in sampling: kwargs=sampling.pop("chat_template_kwargs")
    if "chat_template_kwargs" in spec: kwargs=spec["chat_template_kwargs"]
    kwargs=dict(kwargs) if kwargs else None
    if kwargs is None: mode="omitted"
    elif kwargs==THINKING_OFF: mode="thinking_off"
    elif kwargs.get("enable_thinking") is True: mode="thinking_on"
    else: mode="custom"
    # Which weights answered: a new adapter (or base) revision under the same alias must not reuse old answers.
    identity={k:spec.get(k) for k in ("hf_repo","revision","adapter_repo","adapter_revision")}
    return _canonical({"served_model":spec.get("served_model",spec.get("model","")),"model":identity,"thinking_mode":mode,"chat_template_kwargs":kwargs,"sampling":sampling})

def prediction_digest(record):
    """What a score is made from: the answer and how it was generated. A score row carries it, so a prediction
    regenerated without its rescore (a killed run) is never paired with the old score."""
    return hashlib.sha256(json.dumps({k:record.get(k) for k in ("raw","error","finish_reason","settings")},sort_keys=True,ensure_ascii=False).encode("utf-8")).hexdigest()


# --- run identity -----------------------------------------------------------------------------------------------------
# An --out directory binds to one run identity: the bound config, the selected cases (id -> prompt and gold digest, in
# order), the seeds, each judge, and, per model, its effective settings. Running into the directory again recomputes
# it and refuses a difference before writing anything; nothing is regenerated, repaired or silently reused.
UNBOUND_CONFIG_KEYS=("concurrency","sampling","judge","whitecircle","retention","dataset","filter","limit","seeds")
WEIGHT_SUFFIXES=(".safetensors",".bin",".pt",".pth",".gguf")
JUDGE_FIELDS=("edit_acceptability","question_acceptability")

def sha256_json(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode("utf-8")).hexdigest()

def file_sha256(path):
    digest=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1<<24),b""): digest.update(block)
    return digest.hexdigest()

def tree_sha256(path, wanted):
    """Streaming content hash of the files under ``path`` that ``wanted(file)`` selects (relative names included)."""
    root=pathlib.Path(path); digest=hashlib.sha256()
    for f in sorted(p for p in root.rglob("*") if p.is_file() and wanted(p)):
        digest.update(f.relative_to(root).as_posix().encode()+b"\0"+file_sha256(f).encode()+b"\n")
    return digest.hexdigest()

def adapter_sha256(path):
    """Content hash of a local adapter: its config and weight files, so replacing them in place changes it."""
    return tree_sha256(path,lambda p:p.name=="adapter_config.json" or p.suffix in WEIGHT_SUFFIXES)

TOKENIZER_FILES=("special_tokens_map.json","added_tokens.json","vocab.json","merges.txt","chat_template.jinja","chat_template.json")

def model_dir_sha256(path):
    """Content hash of a local full-model export: its config, weight files and tokenizer files (chat template included)."""
    return tree_sha256(path,lambda p:p.suffix in WEIGHT_SUFFIXES or p.name.startswith(("config","generation_config","tokenizer")) and p.suffix in (".json",".model") or p.name in TOKENIZER_FILES or p.name.endswith(".index.json"))

def chat_template_sha256(value):
    """A chat template given as a file is identified by its content; a literal template by its text."""
    try: path=pathlib.Path(value) if pathlib.Path(value).is_file() else None
    except (OSError,ValueError): path=None  # a literal template too long for a path (ENAMETOOLONG) is text
    return file_sha256(path) if path is not None else hashlib.sha256(str(value).encode("utf-8")).hexdigest()

def model_identity(spec, sampling, models_path):
    """What a model's answers were made with: effective settings, plus the content of local files they came from."""
    identity={"backend":spec.get("backend"),"settings":effective_settings(spec,sampling)}
    if spec.get("backend")=="mock" and spec.get("mock_predictions"):
        path=pathlib.Path(models_path).resolve().parent/spec["mock_predictions"]
        identity["mock_predictions_sha256"]=file_sha256(path) if path.is_file() else None
    if spec.get("adapter_repo") and pathlib.Path(spec["adapter_repo"]).is_dir():
        identity["adapter_sha256"]=adapter_sha256(spec["adapter_repo"])
    if spec.get("hf_repo") and pathlib.Path(str(spec["hf_repo"])).is_dir():
        identity["model_sha256"]=model_dir_sha256(spec["hf_repo"])
    # How the server was started: extra vLLM args and the chat template's content change the answers.
    if spec.get("extra_vllm_args"): identity["extra_vllm_args"]=spec["extra_vllm_args"]
    if spec.get("chat_template"): identity["chat_template_sha256"]=chat_template_sha256(spec["chat_template"])
    return _canonical(identity)

def judge_identity(cfg, primary):
    base=cfg.get("base_url","https://openrouter.ai/api/v1" if primary else "")
    return _canonical({"model":cfg.get("model"),"provider":cfg.get("provider"),"base_url":str(base).rstrip("/"),"temperature":0})

def judge_identities(ec):
    judge=ec.get("judge") or {}
    if not judge.get("enabled"): return {}
    return {"primary":judge_identity(judge,True),**({"second":judge_identity(judge["second"],False)} if judge.get("second") else {})}

def run_identity(ec, cases, seeds, judges):
    bound={k:v for k,v in ec.items() if k not in UNBOUND_CONFIG_KEYS}
    digests=[[c["id"],sha256_json([c["messages"][0]["content"],c["messages"][1]["content"],c.get("country"),c.get("slice"),c.get("version_label")])] for c in cases]
    return _canonical({"config":sha256_json(bound),"case_ids":[c["id"] for c in cases],"cases":sha256_json(digests),"seeds":list(seeds),"judges":judges})

def identity_changes(recorded, current, model_ids, recorded_models):
    """What differs between a recorded run and this call. A judge or model not recorded yet is an addition."""
    changed=[k for k in ("config","seeds") if recorded.get(k)!=current[k]]
    if recorded.get("cases")!=current["cases"] or recorded.get("case_ids")!=current["case_ids"]: changed.append("cases")
    changed+=[f"judge {slot}" for slot,v in current["judges"].items() if recorded.get("judges",{}).get(slot,v)!=v]
    changed+=[f"model {name}" for name,v in model_ids.items() if recorded_models.get(name,v)!=v]
    return changed

def current_scores(root, case_ids, seeds):
    """The score rows of this run: its case x seed set, made from the answer now on record (matching digest)."""
    wanted={(c,s) for c in case_ids for s in seeds}
    digests={(r["model"],r["case_id"],r["seed"]):prediction_digest(r) for r in latest(lines(root/"predictions.jsonl"))}
    rows={(r["model"],r["case_id"],r["seed"]):r for r in latest(lines(root/"scores.jsonl"))}
    return {k:r for k,r in rows.items() if k[1:] in wanted and k in digests and r.get("prediction_sha256")==digests[k]}

def wc_input_row(row_id, prompt, raw):
    """One row of Halo's ``score-offline-grpo`` input: ``prompt`` and ``completions`` (one answer here); ``id`` is carried through."""
    return {"id":row_id,"prompt":prompt,"completions":[raw if raw is not None else ""]}

def white_circle_command(command, input_path, output_path):
    """Pass paths to Halo's policy-only scorer and expose the run directory to the host launcher."""
    cmd=list(command)
    if len(cmd)>=2 and pathlib.Path(cmd[0]).name=="whitehalo" and cmd[1]=="run" and "--" in cmd:
        mount=str(output_path.parent.resolve())
        split=cmd.index("--")
        cmd[split:split]=["--mount",f"{mount}:{mount}"]
    return cmd+["--input",str(input_path),"--output",str(output_path)]

def wc_rewards(rows, wanted_ids):
    """The reward of each wanted row in Halo's output (``rewards``: one value per completion, so exactly one here).
    A row Halo dropped (no score for its completion) is absent, so it counts as unscored."""
    values={}
    for r in rows:
        row_id=r.get("id")
        rewards=r.get("rewards")
        if row_id in wanted_ids and isinstance(rewards,list) and len(rewards)==1:
            value=rewards[0]
            if isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value):
                if row_id in values:
                    raise ValueError(f"White Circle returned more than one reward row for {row_id}")
                values[row_id]=float(value)
    return list(values.values())

def wc_input_digest(records):
    """The prediction set a White Circle input was made from: ``{(case_id, seed): prediction record}``."""
    return sha256_json(sorted([f"{cid}:{seed}",prediction_digest(p)] for (cid,seed),p in records.items()))

def wc_policy(command, cwd):
    """What scores White Circle answers: the command and the content of the files it names (executables excepted)."""
    files={}
    for token in command:
        path=pathlib.Path(cwd)/str(token)
        if path.is_file() and not os.access(path,os.X_OK): files[str(token)]=file_sha256(path)
    return {"command":[str(t) for t in command],"files":files}

def capped_judge_requests(scores, model, prompts, cap):
    requests=(
        (row,pair,field,prompt)
        for row in scores
        if row["model"]==model
        for pair,field,prompt in judge_requests(row,prompts[row["case_id"]])
    )
    return itertools.islice(requests,cap)

def judge_sample(scores, model, prompts, cap):
    return {(row["case_id"],row["seed"],pair) for row,pair,_,_ in capped_judge_requests(scores,model,prompts,cap)}

def persist_judge_sample(out, names, scores, prompts, cap):
    """Record sample membership at the same cap for every scored model, including cached models."""
    path=out/"judge_sample.json"
    saved={
        model:{"max_cases":cap,"pairs":sorted(judge_sample(scores,model,prompts,cap))}
        for model in set(names)|{r["model"] for r in scores}
    }
    temporary=path.with_suffix(".tmp")
    dump(temporary,{"models":saved})
    temporary.replace(path)

def persisted_judge_sample(root, model, cap):
    """The recorded keys when the saved selection matches the current cap."""
    try:
        saved=json.loads((root/"judge_sample.json").read_text(encoding="utf-8"))
        entry=saved["models"][model]
        if isinstance(entry,dict):
            if entry["max_cases"]!=cap:
                return None
            keys=entry["pairs"]
        else:
            # An old entry that fills the cap contains its entire prefix even if it was selected at a higher cap.
            if saved["max_cases"]!=cap or not isinstance(entry,list) or len(entry)!=cap:
                return None
            keys=entry
        if not isinstance(keys,list) or len(keys)>cap or any(
            not isinstance(key,list) or len(key)!=3 or not isinstance(key[0],str)
            or type(key[1]) is not int or not isinstance(key[2],str) for key in keys
        ):
            return None
        selected={tuple(key) for key in keys}
        if len(selected)==len(keys):
            return selected
    except (OSError,ValueError,KeyError,TypeError):
        pass
    return None

def case_prompts_of(manifest, case_ids):
    """Prompts of the run's cases from the dataset file the manifest names, or None when it is gone or changed."""
    cases=dataset_cases(manifest)
    if cases is None or not set(case_ids)<=set(cases): return None
    return {cid:cases[cid]["messages"][0]["content"] for cid in case_ids}

def dataset_cases(manifest, case_ids=None):
    """The dataset rows of the run, keyed by case id, or None when the file is gone or changed."""
    path=pathlib.Path(str(manifest.get("config",{}).get("dataset","")))
    if not path.is_file() or file_sha256(path)!=manifest.get("dataset_sha256"): return None
    rows={}
    with open(path,encoding="utf-8") as f:
        for line in f:
            if line.strip():
                c=json.loads(line)
                if case_ids is None or c["id"] in case_ids: rows[c["id"]]=c
    return rows

def case_families_of(manifest, case_ids):
    """``fund_family_id`` per case, from the dataset the manifest names, or None when the dataset is gone, changed,
    or a case has no family: a bootstrap over families must not silently mix a family with itself or with a case."""
    cases=dataset_cases(manifest,set(case_ids))
    if cases is None or set(cases)!=set(case_ids): return None
    families={cid:cases[cid].get("fund_family_id") for cid in case_ids}
    if any(v is None or isinstance(v,bool) or str(v).strip()=="" for v in families.values()): return None
    return {cid:str(v) for cid,v in families.items()}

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
            if e.response.status_code in (401, 403, 404) or "model_not_found" in e.response.text:
                raise RuntimeError(f"cannot query served model {settings['served_model']!r}: HTTP {e.response.status_code}") from e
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
    identity=manifest["identity"]; case_ids=identity["case_ids"]; seeds=identity["seeds"]
    valid=current_scores(root,case_ids,seeds); predrows=latest(lines(root/"predictions.jsonl"))
    models=sorted(manifest["model_identities"]); judges=identity["judges"]
    cap=int((manifest.get("config",{}).get("judge") or {}).get("max_cases",200)); prompts_cache=[]
    def sample(model):
        """The pairs the current judge settings cover for a model, or None when they cannot be derived."""
        if not prompts_cache: prompts_cache.append(case_prompts_of(manifest,set(case_ids)))
        return persisted_judge_sample(root,model,cap) if prompts_cache[0] is None else judge_sample(valid.values(),model,prompts_cache[0],cap)
    def verdicts(model, slot, path, wanted):
        """A model's judge rows made by the recorded judge, for answers still on record (keyed per matched pair) and
        inside the current capped sample. Returns ``(rows, complete)``: complete only when every pair of the sample has
        a verdict without an error."""
        if slot not in judges: return {}, True
        jhash=sha256_json(judges[slot]); out={}
        for r in lines(path):
            score=valid.get((model,r.get("case_id"),r.get("seed")))
            key=(r.get("case_id"),r.get("seed"),r.get("pair"))
            if r.get("model")==model and r.get("judge")==jhash and score and score["prediction_sha256"]==r.get("prediction_sha256") and (wanted is None or key in wanted): out[key]=r
        if wanted is None: return out, False
        return out, wanted<={k for k,r in out.items() if not r.get("error") and judge_row_verdict(r) is not None}
    report={"baseline":manifest["config"].get("baseline"),"seeds":seeds,"models":{},"comparisons":{},"scorecard":[],
            "primary_finding_metric":{"name":PRIMARY_FINDING_METRIC,
                "description":"mean over cases of the per-case strict finding F1, averaged over seeds; unparsed answers score 0. This is the measure the paired bootstrap resamples."},
            "bootstrap":{"ci95":"case-level: cases are resampled with replacement, each averaged over its seeds",
                         "clustered":{"unit":"fund_family_id","description":"whole fund families are resampled with replacement (case field fund_family_id of the run's dataset), so cases of one family move together"}}}
    families=case_families_of(manifest,case_ids)
    report["bootstrap"]["clustered"]["families"]=len(set(families.values())) if families else None
    if families is None:
        report["bootstrap"]["clustered"]["withheld"]="dataset missing, changed, or a case has no fund_family_id: no fund-family clusters to resample"
    for model in models:
        mrows=[r for k,r in valid.items() if k[0]==model]
        complete=len(mrows)==len(case_ids)*len(seeds)
        allm={}; new_rule_metric={}; allbd={}; baseline_bd={}
        if complete:
            subsets=slice_rows(mrows)
            for sl, subset in subsets.items():
                if not subset: continue  # an empty slice is unmeasured; metrics over nothing would read as perfect
                allm[sl]=aggregate([calculate([r for r in subset if r["seed"]==s]) for s in seeds])
            # The review's additions: per-verdict recall and precision with their denominators, the false-approval
            # rate, the share of approvable answers without findings and the per-case strict F1, over the same rows.
            for sl in ("all","country:BR","country:US"):
                subset=subsets.get(sl) or []
                if not subset: continue
                allbd[sl]=breakdown([[r for r in subset if r["seed"]==s] for s in seeds])
                pseudo=majority_class_rows(subset)
                baseline_bd[sl]=breakdown([[r for r in pseudo if r["seed"]==s] for s in seeds])
            new_rule=[r for r in mrows if r["slice"] in ("fictional_amendment","real_amendment")]
            if new_rule:  # no new-rule case selected: T10 stays unmeasured, not a perfect score over nothing
                new_rule_metric=aggregate([calculate([r for r in new_rule if r["seed"]==s]) for s in seeds])["finding_f1_strict"]
        partner={}
        wanted=sample(model) if judges else None
        primary,primary_complete=verdicts(model,"primary",root/"judge.jsonl",wanted)
        # A mean is published only when every pair of the current sample was judged; otherwise it would describe an
        # unknown subset of them.
        if primary_complete:
            for name in JUDGE_FIELDS:
                vals=[r[name] for r in primary.values() if r.get(name) is not None]
                if vals: partner[name]=statistics.mean(vals)
        judge_errors=[r["error"] for r in primary.values() if r.get("error")]
        if judge_errors: partner["judge_error"]="; ".join(dict.fromkeys(judge_errors))
        elif not primary_complete and "primary" in judges: partner["judge_error"]="judge coverage incomplete: not every pair of the current sample has a verdict"
        # Also report when judge.second was added on a resumed run: the manifest keeps the first config.
        if manifest.get("config",{}).get("judge",{}).get("second") or "second" in judges or lines(root/"judge_second.jsonl"):
            second,second_complete=verdicts(model,"second",root/"judge_second.jsonl",wanted)
            if second_complete:
                for name in JUDGE_FIELDS:
                    vals=[r[name] for r in second.values() if r.get(name) is not None]
                    if vals: partner[name+"_second"]=statistics.mean(vals)
            pairs=[]
            for key, prow in primary.items():
                srow=second.get(key)
                if srow is None: continue
                pv, sv=judge_row_verdict(prow),judge_row_verdict(srow)
                if pv is not None and sv is not None: pairs.append((pv,sv))
            unknown=wanted is None and "primary" in judges and "second" in judges
            if unknown: pairs=[]  # which pairs the capped sample held is unknown, so no agreement can be stated
            partner["judge_agreement_n"]=len(pairs)
            partner["judge_agreement"]=sum(a==b for a,b in pairs)/len(pairs) if pairs else None
            partner["judge_kappa"]=cohen_kappa(pairs)
            second_errors=[r["error"] for r in second.values() if r.get("error")]
            if unknown: second_errors=[*second_errors,"judge sample membership unknown (no dataset or saved selection for the current cap): agreement withheld"]
            if second_errors: partner["judge_second_error"]="; ".join(dict.fromkeys(second_errors))
            elif not second_complete and "second" in judges: partner["judge_second_error"]="judge coverage incomplete: not every pair of the current sample has a verdict"
        wc=root/"whitecircle"/(model+".result.json")
        if wc.exists():
            data=json.loads(wc.read_text(encoding="utf-8"))
            current={(r["case_id"],r["seed"]):r for r in predrows if (model,r["case_id"],r["seed"]) in valid and r["model"]==model}
            if data.get("input_sha256")!=wc_input_digest(current) or data.get("policy_sha256")!=sha256_json(manifest.get("whitecircle_policy")):
                data={"whitecircle_error":"saved White Circle result was not made from this run's current answers and policy; run again"}
            else:
                data={k:v for k,v in data.items() if k not in ("input_sha256","policy_sha256")}
                if "whitecircle_policy_score" in data and data.get("whitecircle_scored")!=1.0:
                    data={**{k:v for k,v in data.items() if k!="whitecircle_policy_score"},"whitecircle_error":f"White Circle scored {data.get('whitecircle_scored')} of the answers; the mean is withheld"}
            partner.update(data)
        ret=root/"retention"/(model+".result.json")
        if ret.exists(): partner["retention"]=json.loads(ret.read_text(encoding="utf-8"))
        modes=sorted({(r.get("settings") or {}).get("thinking_mode","unrecorded") for r in predrows if r["model"]==model})
        report["models"][model]={"slices":allm,"breakdown":allbd,
                                 "majority_baseline":{"label":"majority-class baseline (pseudo-model)",
                                     "description":"answers every case not_approvable with no findings; scored on the same cases and seeds with the same functions, its strict F1 is computed from its zero findings, not hardcoded",
                                     "slices":baseline_bd},
                                 "partner":partner,"new_rule_f1_strict":new_rule_metric,"thinking_modes":modes,"complete":complete,
                                 "missing_rows":len(case_ids)*len(seeds)-len(mrows),"missing_seeds":[s for s in seeds if any((model,c,s) not in valid for c in case_ids)]}
    # The partner of a comparison is a model recorded in this run (its identity is bound by the manifest).
    baseline=report["baseline"] if report["baseline"] in models else None
    metric_comp=("finding_f1_strict","verdict_accuracy","finding_recall_strict")
    def case_value(model, cid, metric):
        values=[]
        for seed in seeds:
            row=valid[(model,cid,seed)]
            values.append(0.0 if metric in ("finding_f1_strict","finding_recall_strict") and not row["parsed"] else calculate([row])[metric])
        return statistics.mean(values)
    def pair_counts(cid, model):
        """``{(gold verdict, answer): count}`` of a model over one case's seeds, for the macro-F1 bootstrap."""
        out={}
        for seed in seeds:
            row=valid[(model,cid,seed)]
            key=(row["gold_overall"],row["overall"]); out[key]=out.get(key,0)+1
        return out
    def merged(units):
        """All ``{(gold, answer): count}`` of a set of units, pooled."""
        out={}
        for value in units.values():
            for pair,n in value.items(): out[pair]=out.get(pair,0)+n
        return out
    def by_family(counts):
        """The same per-case counts pooled per fund family."""
        pooled={}
        for cid,value in counts.items():
            family=families[cid]
            for pair,n in value.items(): pooled.setdefault(family,{})[pair]=pooled.setdefault(family,{}).get(pair,0)+n
        return pooled
    for model in models if baseline else []:
        if model==baseline: continue
        # Paired deltas only over the identical case x seed set: both sides complete, or the comparison is withheld.
        if not (report["models"][model]["complete"] and report["models"][baseline]["complete"]):
            report["comparisons"][model]={"withheld":{"baseline_missing_rows":report["models"][baseline]["missing_rows"],"missing_rows":report["models"][model]["missing_rows"]}}
            continue
        report["comparisons"][model]={}
        cfg=manifest["config"].get("bootstrap",{}); samples=cfg.get("samples",1000); seed=cfg.get("seed",1234)
        for metric in metric_comp:
            deltas={cid:case_value(model,cid,metric)-case_value(baseline,cid,metric) for cid in sorted(case_ids)}
            entry={"delta":statistics.mean(deltas.values()) if deltas else 0.0,"ci95":bootstrap(list(deltas.values()),samples,seed),
                   "ci95_fund_family":None,"fund_family_clusters":None}
            if families:
                # Whole fund families are resampled: the cases of one family move together, so the interval does not
                # pretend that cases of the same family are independent draws.
                per_family={}
                for cid,value in deltas.items():
                    total,count=per_family.get(families[cid],(0.0,0))
                    per_family[families[cid]]=(total+value,count+1)
                entry["ci95_fund_family"]=clustered_ci(per_family,cluster_draws(per_family,samples,seed))
                entry["fund_family_clusters"]=len(per_family)
            report["comparisons"][model][metric]=entry
        # Macro-F1 is not a mean over cases, so its interval recomputes it from the resampled rows of both sides.
        counts_model={cid:pair_counts(cid,model) for cid in sorted(case_ids)}
        counts_base={cid:pair_counts(cid,baseline) for cid in sorted(case_ids)}
        entry={"delta":macro_f1_of_pairs(merged(counts_model))-macro_f1_of_pairs(merged(counts_base)),
               "ci95":macro_f1_delta_ci(counts_model,counts_base,cluster_draws(counts_model,samples,seed)),
               "ci95_fund_family":None,"fund_family_clusters":None}
        if families:
            family_model=by_family(counts_model); family_base=by_family(counts_base)
            entry["ci95_fund_family"]=macro_f1_delta_ci(family_model,family_base,cluster_draws(family_model,samples,seed))
            entry["fund_family_clusters"]=len(family_model)
        report["comparisons"][model]["verdict_macro_f1"]=entry
    specs=[("T1","finding_f1_strict","paired CI lower > 0"),("T2","finding_recall_strict","delta >= 0"),("T3","finding_precision_strict","mean >= baseline"),("T4","recall_insufficient_strict","N/A"),("T5","verdict_macro_f1","mean > baseline"),("T6","verdict_calibration","not measured"),("T7","finding_f1_lenient","N/A"),("T8","edit_acceptability","N/A"),("T9","question_acceptability","N/A"),("T10","finding_f1_strict","new-rule slices"),("G1","citation_existence",">= 0.99"),("G2","citation_support","not measured"),("G3","whitecircle_policy_score","N/A"),("G4","hallucination","not measured")]+[("R"+str(i),"retention","N/A") for i in range(1,7)]
    for ident,metric,gate in specs:
        values={m: (report["models"][m]["new_rule_f1_strict"].get("mean") if ident=="T10" else (report["models"][m]["slices"].get("all",{}).get(metric,{}).get("mean") if metric in METRICS else report["models"][m]["partner"].get(metric))) for m in models}
        report["scorecard"].append({"id":ident,"metric":metric,"gate":gate,"status":"N/A","statuses":{},"values":values})
    for row in report["scorecard"]:
        metric=row["metric"]
        if row["id"] in ("T1", "T2"):
            # Display the same case-weighted quantity as the paired test, including parse failures.
            row["aggregation"]="per_case"
            row["values"]={m:statistics.mean(case_value(m,cid,metric) for cid in case_ids)
                           if report["models"][m]["complete"] and case_ids else None for m in models}
        for model in models:
            if model==baseline or not baseline: continue
            v=row["values"].get(model); status="N/A"
            if "withheld" in report["comparisons"][model]: status="N/A"
            elif row["id"]=="T1": status="PASS" if report["comparisons"][model][metric]["ci95"][0]>0 else "FAIL"
            elif row["id"]=="T2": status="PASS" if report["comparisons"][model]["finding_recall_strict"]["delta"]>=0 else "FAIL"
            elif row["id"]=="T3": status="PASS" if v is not None and v>=row["values"].get(baseline,0) else "FAIL"
            elif row["id"]=="T5": status="PASS" if v is not None and v>row["values"].get(baseline,0) else "FAIL"
            elif row["id"]=="G1": status="PASS" if v is not None and v>=.99 else "FAIL"
            row["statuses"][model]=status
        challengers=[m for m in models if m!=baseline and baseline]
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
        done=report["models"][m]["complete"]
        md.append(f"- {m}: {spec.get('hf_repo','—')}@{spec.get('revision') or '—'}; adapter {spec.get('adapter_repo') or '—'}@{spec.get('adapter_revision') or '—'}; thinking mode {', '.join(report['models'][m].get('thinking_modes') or ['—'])}; rows {'complete' if done else 'INCOMPLETE, '+str(report['models'][m]['missing_rows'])+' (case, seed) rows missing, metrics unavailable'}")
    md += ["", "## Scorecard", "", "| ID | Metric | "+" | ".join(m+" value | "+m+" status" for m in models)+" |", "|---|---|"+"|".join(["---:|---"]*len(models))+"|"]
    for row in report["scorecard"]:
        cells=[row["id"],row["metric"]+(" (per case)" if row.get("aggregation")=="per_case" else "")]
        for m in models: cells += ["—" if row["values"].get(m) is None else str(row["values"][m]), row["statuses"].get(m,"N/A")]
        md.append("| "+" | ".join(cells)+" |")
    md += ["", "## Slice metrics", ""]
    for m in models:
        md += ["### "+m,"", "| Slice | Strict F1 | Strict recall | Verdict accuracy |", "|---|---:|---:|---:|"]
        for sl, vals in report["models"][m]["slices"].items():
            md.append("| "+sl+" | "+" | ".join(str(vals.get(k,{}).get("mean")) for k in ("finding_f1_strict","finding_recall_strict","verdict_accuracy"))+" |")
    md += ["", "## Verdict metrics per country", "", "The primary finding metric is `"+PRIMARY_FINDING_METRIC+"`: "+report["primary_finding_metric"]["description"]+""]
    for m in models:
        if not report["models"][m]["breakdown"]: continue
        md += ["","### "+m,"", "| Slice | Verdict accuracy | Macro-F1 | False approvals | Approvable, no findings | Strict F1 micro | Strict F1 per-case mean (primary) |", "|---|---:|---:|---:|---:|---:|---:|"]
        for sl, bd in report["models"][m]["breakdown"].items():
            fa=bd["false_approval"]; zf=bd["approvable_zero_findings"]
            md.append("| "+sl+" | "+" | ".join([
                str(bd["verdict_accuracy"]["mean"]), str(bd["verdict_macro_f1"]["mean"]),
                "—" if fa["rate"] is None else f"{fa['rate']:.4f} ({fa['answered_approvable']}/{fa['gold_not_approvable']})",
                "—" if zf["rate"] is None else f"{zf['rate']:.4f} ({zf['count']}/{zf['answers']})",
                str(bd["strict_f1_micro"]["mean"]), str(bd["strict_f1_case_mean"]["mean"])])+" |")
        md += ["", "| Slice | Verdict | Gold (denominator) | Predicted | Recall | Precision |", "|---|---|---:|---:|---:|---:|"]
        for sl, bd in report["models"][m]["breakdown"].items():
            for verdict, v in bd["verdicts"].items():
                md.append(f"| {sl} | {verdict} | {v['gold']} | {v['predicted']} | "+("—" if v["recall"] is None else str(v["recall"]))+" | "+("—" if v["precision"] is None else str(v["precision"]))+" |")
    md += ["", "## Majority-class baseline", "", "A pseudo-model that answers every case `not_approvable` with no findings, scored on the same cases and seeds with the same functions. Its strict F1 is computed from its zero findings, not assumed. A clean case (no gold finding) answered with no finding counts as perfect under this codebase's convention, so the per-case mean is above 0 wherever the slice has clean cases; the micro value is 0 whenever the slice has a gold finding."]
    for m in models:
        baseline_slices=report["models"][m]["majority_baseline"]["slices"]
        if not baseline_slices: continue
        md += ["","### "+m,"", "| Slice | Verdict accuracy | Macro-F1 | False approvals | Strict F1 micro | Strict F1 per-case mean |", "|---|---:|---:|---:|---:|---:|"]
        for sl, bd in baseline_slices.items():
            fa=bd["false_approval"]
            md.append("| "+sl+" | "+" | ".join([str(bd["verdict_accuracy"]["mean"]), str(bd["verdict_macro_f1"]["mean"]),
                "—" if fa["rate"] is None else f"{fa['rate']:.4f} ({fa['answered_approvable']}/{fa['gold_not_approvable']})",
                str(bd["strict_f1_micro"]["mean"]), str(bd["strict_f1_case_mean"]["mean"])])+" |")
        md += ["", "| Slice | Verdict | Gold (denominator) | Recall |", "|---|---|---:|---:|"]
        for sl, bd in baseline_slices.items():
            for verdict, v in bd["verdicts"].items():
                md.append(f"| {sl} | {verdict} | {v['gold']} | "+("—" if v["recall"] is None else str(v["recall"]))+" |")
    md += ["", "## Paired comparisons", ""]
    for m, comps in report["comparisons"].items():
        if "withheld" in comps:
            md.append(f"- {m}: not compared with the baseline: rows missing, baseline {comps['withheld']['baseline_missing_rows']}, {m} {comps['withheld']['missing_rows']} (rerun the run into the same --out to fill them)")
            continue
        for metric, v in comps.items():
            line=f"- {m} {metric}: delta {v['delta']:.6f}, 95% CI (case-level) [{v['ci95'][0]:.6f}, {v['ci95'][1]:.6f}]"
            if v.get("ci95_fund_family") is not None:
                line+=f", 95% CI (fund-family cluster, {v['fund_family_clusters']} families) [{v['ci95_fund_family'][0]:.6f}, {v['ci95_fund_family'][1]:.6f}]"
            else: line+=", fund-family cluster CI withheld: "+str(report["bootstrap"]["clustered"].get("withheld"))
            md.append(line)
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



def prepare(args):
    """Validate a call and what it binds to; writes nothing. Raises ValueError when --out holds a different run."""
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
    schema=ec.get("finding_schema")
    if schema not in (None,"audited_v1"):
        raise ValueError(f"unknown finding schema: {schema}")
    defects=AUDITED_DEFECTS if schema else ("conflict",)
    for case in cases:
        gold=json.loads(case["messages"][1]["content"])
        if any(f.get("type") not in (*defects,"insufficient_information") for f in gold["findings"]):
            raise ValueError(f"{case['id']}: reference types disagree with finding schema {schema or 'legacy'}")
    seeds=ec.get("seeds",[0]); out=pathlib.Path(args.out).resolve()
    identity=run_identity(ec,cases,seeds,judge_identities(ec))
    model_ids={n:model_identity(specs[n],ec.get("sampling",{}),models_path) for n in names}
    manifest=None
    if (out/"manifest.json").exists():
        manifest=json.loads((out/"manifest.json").read_text(encoding="utf-8"))
        if "identity" not in manifest: raise ValueError(f"{out} was made by an older fteval and holds no run identity; use a new --out")
        changed=identity_changes(manifest["identity"],identity,model_ids,manifest["model_identities"])
        if changed: raise ValueError(f"{out} holds a run with a different {', '.join(changed)}; nothing was written; use a new --out")
    elif any((out/f).exists() for f in ("predictions.jsonl","scores.jsonl")):
        raise ValueError(f"{out} holds answers but no manifest.json; use a new --out")
    return argparse.Namespace(ec=ec,specs=specs,names=names,cases=cases,seeds=seeds,out=out,identity=identity,model_ids=model_ids,manifest=manifest,
                              eval_path=eval_path,models_path=models_path,dataset_path=dp)


def run(args):
    plan=prepare(args)
    ec,specs,names,cases,seeds,out,manifest,models_path,eval_path=(plan.ec,plan.specs,plan.names,plan.cases,plan.seeds,plan.out,plan.manifest,plan.models_path,plan.eval_path)
    out.mkdir(parents=True,exist_ok=True)
    manifest_path=out/"manifest.json"
    resolved_config=dict(ec); resolved_config["dataset"]=str(plan.dataset_path)
    config_sha=hashlib.sha256(eval_path.read_bytes()).hexdigest()
    if manifest is None:
        manifest={"created_utc":datetime.now(timezone.utc).isoformat(),"fteval_version":__version__,"git_commit":None,"dataset_sha256":file_sha256(plan.dataset_path),"models":{},"model_identities":{},"hardware":os.getenv("FTEVAL_HARDWARE")}
        try:
            manifest["git_commit"]=subprocess.check_output(["git","rev-parse","HEAD"],cwd=pathlib.Path(__file__).resolve().parents[1],stderr=subprocess.DEVNULL,text=True).strip()
        except (OSError,subprocess.CalledProcessError):
            pass
    # Judges and models not recorded yet are added; everything else matched the recorded identity (prepare).
    manifest["identity"]={**plan.identity,"judges":{**(manifest.get("identity") or {}).get("judges",{}),**plan.identity["judges"]}}
    manifest["model_identities"].update(plan.model_ids)
    manifest["config"]=resolved_config; manifest["config_sha256"]=config_sha
    if (ec.get("whitecircle") or {}).get("enabled"): manifest["whitecircle_policy"]=wc_policy(ec["whitecircle"].get("command",[]),eval_path.parent)
    dump(manifest_path,manifest)
    pred_by_key={(r["model"],r["case_id"],r["seed"]):r for r in latest(lines(out/"predictions.jsonl"))}
    # A request that failed (HTTP error, timeout) is sent again on resume; a truncated answer is not.
    existing={k for k,r in pred_by_key.items() if not r.get("error")}
    sampling=ec.get("sampling",{})
    # A score counts only if it was made from the prediction now on record; otherwise it is made again.
    scored={k for k,r in {(r["model"],r["case_id"],r["seed"]):r for r in lines(out/"scores.jsonl")}.items() if k in existing and r.get("prediction_sha256")==prediction_digest(pred_by_key[k])}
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
            score=clean_row(case,pred,name,seed,audited=ec.get("finding_schema")=="audited_v1")
            score["prediction_sha256"]=prediction_digest(record)
            with append_lock:
                with open(out/"scores.jsonl","a",encoding="utf-8") as f:
                    f.write(json.dumps(score,ensure_ascii=False)+"\n"); f.flush()
            scored.add(key)
    for name in names:
        # Cached answers first: any without a score for that very answer is scored again from the saved prediction.
        for case in cases:
            for seed in seeds:
                key=(name,case["id"],seed)
                if key in existing:
                    record=pred_by_key[key]; pred={k:v for k,v in record.items() if k not in ("model","case_id","seed")}
                    persist_score(name,case,seed,pred,record)
        pending=[(case,seed) for case in cases for seed in seeds if (name,case["id"],seed) not in existing]
        if specs[name]["backend"]=="openai" and pending:
            workers=max(1,int(ec.get("concurrency",1)))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures={pool.submit(prediction_for,specs[name],case,seed,models_path,sampling):(case,seed) for case,seed in pending}
                for future in as_completed(futures):
                    case,seed=futures[future]
                    persist_score(name,case,seed,future.result())
        else:
            for case,seed in pending:
                persist_score(name,case,seed,prediction_for(specs[name],case,seed,models_path,sampling))
        # The model's rows are complete: only now is its provenance recorded.
        manifest["models"][name]={k:v for k,v in specs[name].items() if k!="mock_predictions"}
        dump(manifest_path,manifest)
    # Optional stages use persisted predictions; report generation remains offline.
    optional_stages(out,ec,specs,names,cases,eval_path,list(current_scores(out,[c["id"] for c in cases],seeds).values()))
    summarize(out)


def judge_requests(row, prompt):
    """The judge request for each strict-matched conflict or insufficient_information finding of one answer."""
    for gi,pi in match_findings(row["pred_findings"],row["gold_findings"],prompt)["strict"]:
        gold=row["gold_findings"][gi]; pred=row["pred_findings"][pi]
        typ=gold.get("type")
        if typ in DEFECTS:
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
        provisions_text=[]
        for pid in sorted(provisions(gold)|provisions(pred)):
            match=re.search(r"\["+re.escape(pid)+r"\](.*?)(?=\n\s*\[[^\]]+\]|\Z)",prompt,re.S)
            if match: provisions_text.append("["+pid+"] "+match.group(1)[:1500])
        yield f"{gi}:{pi}", field, task+"\nProvision text:\n"+("\n".join(provisions_text) or "(none cited)")+"\nReturn only JSON {\"acceptable\":true|false,\"reason\":string}."


def run_judge(path, identity, api_key, names, scores, prompts, max_cases):
    """Send each matched pair to one judge and append a verdict row per (model, case, seed, pair). The cache key is the
    judge identity plus the prompt, so another judge never reuses a verdict; the row carries the digest of the answer
    it judges, which is what the report checks."""
    import httpx
    jhash=sha256_json(identity); rows=lines(path)
    cached={r["key"]:{k:v for k,v in r.items() if k in ("key","reason","error",*JUDGE_FIELDS)} for r in rows if r.get("key") and (r.get("error") or any(r.get(k) is not None for k in JUDGE_FIELDS))}
    have={(r.get("key"),r.get("model"),r.get("case_id"),r.get("seed"),r.get("pair"),r.get("prediction_sha256")) for r in rows}
    for model in names:
        for row,pair,field,prompt in capped_judge_requests(scores,model,prompts,max_cases):
            key=sha256_json({"judge":identity,"prompt":prompt})
            if key not in cached:
                try:
                    payload={"model":identity["model"],"messages":[{"role":"user","content":prompt}],"temperature":0,**({"provider":identity["provider"]} if identity["provider"] else {})}
                    response=httpx.post(identity["base_url"]+"/chat/completions",headers={"Authorization":"Bearer "+api_key},json=payload,timeout=120)
                    response.raise_for_status(); raw=response.json()["choices"][0]["message"]["content"]
                    verdict, reason=judge_verdict(raw); cached[key]={"key":key,field:verdict,"reason":reason}
                except Exception as e: cached[key]={"key":key,"error":str(e)}
            mark=(key,model,row["case_id"],row["seed"],pair,row["prediction_sha256"])
            if mark not in have:
                entry={**cached[key],"model":model,"judge":jhash,"case_id":row["case_id"],"seed":row["seed"],"pair":pair,"prediction_sha256":row["prediction_sha256"]}
                with open(path,"a",encoding="utf-8") as f: f.write(json.dumps(entry,ensure_ascii=False)+"\n")
                have.add(mark)


def optional_stages(out, ec, specs, names, cases, eval_path, scores):
    """``scores``: the run's current score rows (see current_scores)."""
    judge=ec.get("judge",{}); judges=judge_identities(ec)
    if judges:
        # Score rows omit the prompt (about 280k characters per case); look it up from the dataset.
        prompts={c["id"]:c["messages"][0]["content"] for c in cases}; max_cases=int(judge.get("max_cases",200))
        persist_judge_sample(out,names,scores,prompts,max_cases)
        api_key=os.getenv(judge.get("api_key_env","OPENROUTER_API_KEY"),"")
        if api_key:
            run_judge(out/"judge.jsonl",judges["primary"],api_key,names,scores,prompts,max_cases)
            second=judge.get("second") or {}
            second_key=os.getenv(str(second.get("api_key_env") or ""),"") if second.get("api_key_env") else ""
            if second_key: run_judge(out/"judge_second.jsonl",judges["second"],second_key,names,scores,prompts,max_cases)

    current={(r["model"],r["case_id"],r["seed"]) for r in scores}
    wc=ec.get("whitecircle",{})
    if wc.get("enabled"):
        for model in names:
            wd=out/"whitecircle"; wd.mkdir(exist_ok=True)
            pred={(p["case_id"],p["seed"]):p for p in latest(lines(out/"predictions.jsonl")) if p["model"]==model and (model,p["case_id"],p["seed"]) in current}
            inp=wd/(model+".input.jsonl"); result=wd/(model+".result.json")
            casemap={c["id"]:c for c in cases}; seeds=ec.get("seeds",[0])
            with open(inp,"w",encoding="utf-8") as f:
                for (cid,seed),p in pred.items(): f.write(json.dumps(wc_input_row(f"{cid}:{seed}",casemap[cid]["messages"][0]["content"],p.get("raw")),ensure_ascii=False)+"\n")
            output=wd/(model+".output.jsonl"); cmd=white_circle_command(wc.get("command",[]),inp,output)
            try:
                output.unlink(missing_ok=True)
                proc=subprocess.run(cmd,cwd=eval_path.parent,capture_output=True,text=True)
                if proc.returncode:
                    data={"whitecircle_error":(proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()}
                else:
                    vals=wc_rewards(lines(output),{f"{cid}:{seed}" for cid,seed in pred})
                    data={"whitecircle_policy_score":statistics.mean(vals) if vals else None,"whitecircle_scored":len(vals)/len(pred) if pred else 0.0}
                # The saved score is bound to the answers it scored and the policy that scored them (checked by the report).
                bound={"input_sha256":wc_input_digest(pred),"policy_sha256":sha256_json(wc_policy(wc.get("command",[]),eval_path.parent))}
                dump(result,{**data,**bound})
            except Exception as e: dump(result,{"whitecircle_error":str(e),"input_sha256":wc_input_digest(pred),"policy_sha256":sha256_json(wc_policy(wc.get("command",[]),eval_path.parent))})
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
