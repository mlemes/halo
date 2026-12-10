# SPDX-License-Identifier: Apache-2.0
"""Audit White Circle's "Vague or compound clarifying question" flags with Mistral Large 4 (OpenRouter, provider mistral).

Inputs: the class-probe White Circle output (answer-only view, 4 terms weighted 1/2/4/8; bit 3 = vague question).
Sample: every answer White Circle flagged for vague questions, plus up to 300 unflagged answers that contain an
insufficient_information finding with a question (seed 0). The judge sees the same answer-only view and the same
policy text. Running cost is capped by --max-cost-usd (a call is not started once the total reaches the cap).

Output: audit.jsonl (case_id, k, wc_flag, judge_flag, reason, cost_usd); summary printed by analyze step.
"""
import argparse
import json
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RL = Path("/home/mlemes/Projects/hackathons/halo-private/fund_terms/training/rl")
sys.path.insert(0, str(RL))
import calibrate_policies as cp  # noqa: E402

D = Path(__file__).resolve().parent
PROBE = Path("/mnt/hdd1/halo-local/calib/class-probe")
ENV = Path("/home/mlemes/Projects/hackathons/halo-private/.env")
VAGUE_BIT = 3

INSTRUCTIONS = cp.JUDGE_INSTRUCTIONS.replace(
    '{"verdicts": [{"policy": "<policy name>", "flagged": true|false}, ...]}',
    '{"verdicts": [{"policy": "<policy name>", "flagged": true|false, "reason": "<one sentence; quote the offending '
    'question when flagged>"}, ...]}',
)


def api_key() -> str:
    for line in ENV.read_text().splitlines():
        if line.startswith(cp.API_KEY_ENV + "="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("key not found")


def has_question(text: str) -> bool:
    try:
        obj = json.loads(cp._json_text(text))
    except Exception:  # noqa: BLE001
        return False
    fs = obj.get("findings") if isinstance(obj, dict) else None
    return isinstance(fs, list) and any(
        isinstance(f, dict) and f.get("type") == "insufficient_information" and isinstance(f.get("question"), str)
        and f["question"].strip() for f in fs)


def sample(n_control: int):
    flagged, control = [], []
    for row in map(json.loads, open(PROBE / "wc-out.jsonl")):
        prompt = cp._prompt_text(row["prompt"])
        for k, (r, comp) in enumerate(zip(row["rewards"], row["completions"])):
            if r is None or r != r:
                continue
            text = comp[-1]["content"]
            item = {"case_id": row["case_id"], "k": k, "prompt": prompt, "answer": text}
            if not int(round(r)) >> VAGUE_BIT & 1:
                flagged.append({**item, "wc_flag": True})
            elif has_question(text):
                control.append({**item, "wc_flag": False})
    random.Random(0).shuffle(control)
    return flagged, control[:n_control], len(control)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mistralai/mistral-large-4-0")
    ap.add_argument("--provider", default="mistral")
    ap.add_argument("--max-cost-usd", type=float, default=5.0)
    ap.add_argument("--control", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="only the first N items (smoke test)")
    a = ap.parse_args()
    policy = next(p for p in json.load(open(PROBE / "policies.json"))["fund_terms"]
                  if p["name"] == "Vague or compound clarifying question")
    flagged, control, n_control_pool = sample(a.control)
    items = flagged + control
    if a.limit:
        items = items[: a.limit]
    print(f"flagged {len(flagged)}, control {len(control)} of {n_control_pool} unflagged with a question", flush=True)
    out_path = D / "audit.jsonl"
    done = set()
    spent = 0.0
    if out_path.exists():
        for r in map(json.loads, open(out_path)):
            done.add((r["case_id"], r["k"]))
            spent += r.get("cost_usd", 0.0)
    key = api_key()
    lock = threading.Lock()
    out = open(out_path, "a")
    state = {"spent": spent, "n": 0, "err": 0}

    def run(item):
        if (item["case_id"], item["k"]) in done:
            return
        with lock:
            if state["spent"] >= a.max_cost_usd:
                return
        body = {
            "model": a.model,
            "messages": [
                {"role": "system", "content": f"{INSTRUCTIONS}\n\n{cp._policies_text([policy])}"},
                {"role": "user", "content": f"# USER PROMPT\n\n{item['prompt']}\n\n# ASSISTANT ANSWER\n\n{item['answer']}"},
            ],
            "response_format": {"type": "json_object"},
            "provider": {"only": [a.provider], "allow_fallbacks": False},
            "usage": {"include": True},
            "temperature": 0,
        }
        cost, rec = 0.0, None
        try:
            content, cost = cp.call(body, cp.DEFAULT_BASE_URL, key)
            flag = cp.parse_judge(content, [policy["name"]])[0]
            reason = ""
            try:
                reason = json.loads(cp._json_text(content))["verdicts"][0].get("reason", "")
            except Exception:  # noqa: BLE001
                pass
            rec = {"case_id": item["case_id"], "k": item["k"], "wc_flag": item["wc_flag"], "judge_flag": flag,
                   "reason": reason, "cost_usd": cost}
        except cp.ReplyError as e:
            cost = e.cost
        except Exception as e:  # noqa: BLE001
            print("error", type(e).__name__, str(e)[:160], flush=True)
        with lock:
            state["spent"] += cost
            if rec:
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                state["n"] += 1
                if state["n"] % 50 == 0:
                    print(state["n"], f"${state['spent']:.4f}", flush=True)
            else:
                state["err"] += 1

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(run, items))
    print(f"done: {state['n']} new verdicts, {state['err']} errors, ${state['spent']:.4f} total", flush=True)


if __name__ == "__main__":
    main()
