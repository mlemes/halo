# SPDX-License-Identifier: Apache-2.0
"""White Circle flag rows for `build_groups.py merge`: {case_id, prompt, completions, flags: [{policy_id: bool} x 4]}.

Inputs: the combined rollouts (combine_rollouts.py output; prompt and completions are copied from it so merge's
transcript hash matches), one or more per-answer flag files written by wc_policy_flags.py (rows {case_id, k, metrics};
a policy is emitted only when a metric key containing its id exists; rows with an error are skipped), and optionally the
2026-12-09 class-probe White Circle output (rewards bit-coded as passes: bit 0 rule conflict, bit 1 internal
contradiction, bit 3 vague question). Probe rows contain only those three measured policies. A group is written only
when every answer has every applicable flag, and only when the scored text equals the rollout's final answers (--wc-in).

Usage: make_flag_rows.py --rollouts R --wc-in wc-in.jsonl --flags flags.jsonl [--probe wc-out.jsonl] --out rows.jsonl
"""
import argparse
import json

POLICIES = ("37f1efd5-d76d-4d0a-825d-98c43679042c", "4f55cfc6-46fc-4a2b-95c6-922195eda3af",
            "74e02e9e-e8cb-4e1e-952a-b10b77f15472", "c825e22a-8863-49a1-968d-7640283f1641")
U, RULE, INT, VAG = POLICIES


def text(completion) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        return completion.get("content") or ""
    for message in reversed(completion or []):
        if isinstance(message, dict) and message.get("role", "assistant") == "assistant":
            return message.get("content") or ""
    return ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--wc-in", required=True, help="the transcripts White Circle scored")
    ap.add_argument("--flags", nargs="+", required=True)
    ap.add_argument("--probe")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    flags = {}
    for path in a.flags:
        for r in map(json.loads, open(path)):
            if r.get("error"):
                continue
            metrics = r.get("metrics") or {}
            flags[(r["case_id"], int(r["k"]))] = {
                p: any(p in key and bool(value) for key, value in metrics.items())
                for p in POLICIES
                if any(p in key for key in metrics)
            }
    probe = 0
    if a.probe:
        for row in map(json.loads, open(a.probe)):
            for k, reward in enumerate(row["rewards"]):
                if (row["case_id"], k) not in flags and reward is not None and reward == reward:
                    bits = int(round(reward))
                    flags[(row["case_id"], k)] = {RULE: not bits & 1, INT: not bits >> 1 & 1, VAG: not bits >> 3 & 1}
                    probe += 1
    scored = {r["case_id"]: [text(c) for c in r["completions"]] for r in map(json.loads, open(a.wc_in))}
    written = mismatched = 0
    with open(a.out, "w") as out:
        for row in map(json.loads, open(a.rollouts)):
            fl = [flags.get((row["case_id"], k)) for k in range(len(row["completions"]))]
            if any(f is None for f in fl):
                continue
            if scored.get(row["case_id"]) != [text(c) for c in row["completions"]]:
                mismatched += 1
                continue
            out.write(json.dumps({"case_id": row["case_id"], "prompt": row["prompt"], "completions": row["completions"],
                                  "flags": fl}, ensure_ascii=False) + "\n")
            written += 1
    print(json.dumps({"groups_written": written, "text_mismatch": mismatched, "answers_from_probe": probe}))


if __name__ == "__main__":
    main()
