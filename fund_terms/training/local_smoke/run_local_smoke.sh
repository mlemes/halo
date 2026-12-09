#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Local end-to-end smoke of the Fund Terms SFT and offline GRPO frameworks on one consumer GPU, with a 17M-parameter
# random Nemotron-H (real Lightning tokenizer and chat template) and the shortest real cases. No paid compute, no
# external API: White Circle scores are faked. Checks mechanics only; the tiny model learns nothing useful.
#
# Needs: HALO_VENV (Halo 1.3.0 deps: `uv sync --frozen --no-install-package causal-conv1d --no-dev --extra modal`; the
# modal extra is for `import modal_app`, which step 9 does), VLLM_VENV
# (`uv pip install vllm==0.27.1`), DATASET (dir with train.jsonl and validation.jsonl), WORK (scratch dir).
set -euo pipefail

HALO=$(cd "$(dirname "$0")/../../.." && pwd)
: "${HALO_VENV:?}" "${VLLM_VENV:?}" "${DATASET:?}" "${WORK:?}"
PY="$HALO_VENV/bin/python"
RL="$HALO/fund_terms/training/rl"
SFT="$HALO/fund_terms/training/sft"
CHECKS="$HALO/fund_terms/training/local_smoke/checks.py"
# Halo refuses a non-empty output dir, and a rerun would mix old artifacts with new ones: WORK must be new or empty.
if [ -d "$WORK" ] && [ -n "$(ls -A "$WORK")" ]; then
  echo "WORK=$WORK is not empty; give each smoke run a new or empty directory (nothing was changed)" >&2; exit 2
fi
mkdir -p "$WORK/src"
rm -f "$WORK/asserted.json"   # every assertion below appends one JSON line here; the README's "asserted" table is this file

# 1. Tiny model with the pinned tokenizer: Halo's TINY_NEMOTRON_H_NO_LATENT_FAMILY, Lightning's shape (no latent
#    projections; build_tiny.py asserts that).
"$PY" "$HALO/fund_terms/training/local_smoke/build_tiny.py" "$WORK/tiny"

# 2. The 96 shortest train and 16 shortest validation cases, unmodified (US cases, 5.2k-6.3k tokens).
"$PY" - "$DATASET" "$WORK/src" <<'EOF'
import json, sys
src, out = sys.argv[1], sys.argv[2]
for split, n in [("train", 96), ("validation", 16)]:
    rows = sorted((sum(len(m["content"]) for m in json.loads(l)["messages"]), l) for l in open(f"{src}/{split}.jsonl"))
    open(f"{out}/{split}.jsonl", "w").writelines(l for _, l in rows[:n])
EOF

# 3. Prepare (and check the overlength filter drops cases at a lower cap).
(cd "$SFT" && "$PY" prepare_data.py --source "$WORK/src" --out "$WORK/prepared" --max-length 7168)
(cd "$SFT" && "$PY" prepare_data.py --source "$WORK/src" --out "$WORK/prepared-filter" --max-length 6000 --no-save-to-disk)
"$PY" - "$WORK" <<'EOF'
import json, sys
w = sys.argv[1]
full = json.load(open(f"{w}/prepared/length_report.json")); cut = json.load(open(f"{w}/prepared-filter/length_report.json"))
assert full["kept"] == {"train": 96, "validation": 16} and not any(full["dropped"].values()), full["kept"]
dropped = {k: len(v) for k, v in cut["dropped"].items()}
assert sum(dropped.values()) > 0 and sum(cut["kept"].values()) + sum(dropped.values()) == 112, (cut["kept"], dropped)
open(f"{w}/asserted.json", "a").write(json.dumps({"check": "prepare", "kept_at_7168": full["kept"], "kept_at_6000": cut["kept"], "dropped_at_6000": dropped}) + "\n")
print({"kept_at_7168": full["kept"], "kept_at_6000": cut["kept"], "dropped_at_6000": dropped})
EOF

# 4. SFT from the real config. Local deviations: tiny model, EP=1, SDPA (no flash-attn), packing off (packed Mamba
#    rows need the causal_conv1d kernels, which need nvcc 13 to build), 24 steps, no W&B.
"$PY" - "$SFT/configs/nemotron-3.5-lightning-ep8-lora-fund-terms.yaml" "$WORK" <<'EOF'
import sys, yaml
c, w = yaml.safe_load(open(sys.argv[1])), sys.argv[2]
c.pop("model_revision"); c.pop("ep_buffer_backend")
c.update(model_name_or_path=f"{w}/tiny", dataset=[f"{w}/prepared/hf_dataset"], expert_parallel_size=1,
         attn_implementation="sdpa", packing=False, max_length=7168, gradient_accumulation_steps=2, max_steps=24,
         warmup_steps=2, eval_steps=8, save_steps=8, output_dir=f"{w}/sft-out", report_to="none",
         dataloader_num_workers=0)
yaml.safe_dump(c, open(f"{w}/sft-local.yaml", "w"), sort_keys=False)
EOF
(cd "$HALO" && "$HALO_VENV/bin/torchrun" --nproc_per_node=1 scripts/training/sft.py "$WORK/sft-local.yaml")
CKPT=$(cd "$SFT" && "$PY" -c "import sys, modal_app as m; print(m.select_best_checkpoint(sys.argv[1])['best_checkpoint'])" "$WORK/sft-out")
(cd "$SFT" && "$PY" -c "import sys, modal_app as m; exec(compile(m.RELOAD_CHECK, 'rc', 'exec'))" "$CKPT")
# The merged export keeps every routed expert of the base (key, shape, finite) and some moved: expert LoRA folded in.
"$PY" "$CHECKS" experts "$WORK/tiny" "$CKPT"
# Halo's own SFT row path and completion-only collator, on a real row: the decoded supervised span.
"$PY" "$CHECKS" sft-labels "$WORK/tiny" "$WORK/sft-local.yaml" "$WORK/prepared/train.jsonl"

# 5. Serve V2 with the Modal app's vLLM flags. Local deviations: TP=1, 16k context (the tiny config says 1024;
#    Nemotron-H attention has no position encoding), default mamba backend and sampler (flashinfer JIT needs ninja).
VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 "$VLLM_VENV/bin/vllm" serve "$CKPT" \
  --served-model-name v2-tiny --port 8011 --max-model-len 16384 --gpu-memory-utilization 0.8 --enable-prefix-caching \
  --async-scheduling --mamba-ssm-cache-dtype float16 --reasoning-parser nemotron_v3 --trust-remote-code \
  > "$WORK/vllm.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT
until curl -sf localhost:8011/v1/models >/dev/null; do kill -0 $VLLM_PID; sleep 2; done

# 6. Rollouts: four single-turn answers per case, from the one-message SFT/eval prompt.
CASES_SHA=$(sha256sum "$WORK/prepared/train.jsonl" | cut -d' ' -f1)
rm -f "$WORK/rollouts.jsonl"*
(cd "$RL" && "$PY" collect_rollouts.py --cases "$WORK/prepared/train.jsonl" --out "$WORK/rollouts.jsonl" \
  --base-url http://localhost:8011/v1 --model v2-tiny --n-cases 8 --seed 0 --group-size 4 --max-tokens 512 \
  --revision local-tiny --model-dir "$CKPT" --cases-sha256 "$CASES_SHA")
kill $VLLM_PID; wait $VLLM_PID 2>/dev/null || true

# 7. SMOKE ONLY: a random model scores 0 everywhere, and equal-reward groups train nothing, so the reference answer
#    replaces completion 0 of each group before scoring. Never do this for a real run. That injection and the fake
#    White Circle fractions bypass reward discrimination, so the next check scores a gold answer, a near miss, a
#    worsening edit and a wrong verdict through the real task_score entry point.
"$PY" "$CHECKS" near-miss "$WORK/prepared/train.jsonl"
"$PY" - "$WORK" <<'EOF'
import json, sys
w = sys.argv[1]
cases = {json.loads(l)["id"]: json.loads(l) for l in open(f"{w}/prepared/train.jsonl")}
with open(f"{w}/rollouts-inject.jsonl", "w") as out:
    for line in open(f"{w}/rollouts.jsonl"):
        r = json.loads(line); r["completions"][0] = cases[r["case_id"]]["messages"][1]["content"]
        out.write(json.dumps(r, ensure_ascii=False) + "\n")
EOF

# The injected rollouts are a smoke-only edit of the collected ones; they inherit its manifest (case file, revision,
# export digest) so the merge below still checks all three. Only the rollout-content digest is re-recorded: the
# injection edited the content on purpose (smoke only), and the merge still compares the file with that digest.
cp "$WORK/rollouts.jsonl.manifest.json" "$WORK/rollouts-inject.jsonl.manifest.json"
(cd "$RL" && "$PY" - "$WORK/rollouts-inject.jsonl" <<'EOF'
import json, sys
import collect_rollouts as cr
path = sys.argv[1] + ".manifest.json"
manifest = json.load(open(path))
manifest["rollouts_sha256"] = cr.rollouts_digest(sys.argv[1])
json.dump(manifest, open(path, "w"), indent=2)
EOF
)

# 8. Fake White Circle scores, then the two matched arm files with the rendered-length check.
(cd "$RL" && "$PY" build_groups.py prepare --rollouts "$WORK/rollouts-inject.jsonl" --out "$WORK/wc_in.jsonl")
(cd "$RL" && "$PY" build_groups.py fake-wc --in "$WORK/wc_in.jsonl" --out "$WORK/wc_scored.jsonl" --seed 0)
rm -rf "$WORK/arms"   # the merge refuses a directory it did not write; the smoke owns this one
(cd "$RL" && "$PY" build_groups.py merge --rollouts "$WORK/rollouts-inject.jsonl" --cases "$WORK/prepared/train.jsonl" \
  --wc-scored "$WORK/wc_scored.jsonl" --out-dir "$WORK/arms" --group-size 4 --tokenizer "$CKPT" \
  --max-prompt-tokens 16384 --max-completion-tokens 1024 --cases-sha256 "$CASES_SHA" --allow-unverified \
  --export-dir "$CKPT")
# --allow-unverified is smoke only: the case digest here comes from the file itself (a production merge takes it from
# --release-sums, the dataset release's SHA256SUMS), while the rollout manifest and the export digest are still checked, as the collector wrote them.
# The merge publishes generations/<id>/ under "$WORK/arms" and a CURRENT pointer; both consumers resolve it once.
GEN=$(cd "$RL" && "$PY" -c "import sys, build_groups as b; print(b.resolve_generation(sys.argv[1])[0])" "$WORK/arms")
# The merge report: lengths are Halo's own renderer (build_groups.halo_measurer); the guard is modal_app's, at DP=1 here.
"$PY" - "$WORK" "$RL" <<'EOF'
import json, sys
sys.path.insert(0, sys.argv[2])
import arm_guard
w = sys.argv[1]
import build_groups
report = json.load(open(f"{build_groups.resolve_generation(w + '/arms')[0]}/report.json"))
assert report["export_digest"] and report["verified"] is False  # carried from the rollout manifest; smoke merge is unverified
assert report["kept"] > 0 and report["lengths"]["counted"] == report["kept"] and report["lengths"]["completion_cap"] == 1024
assert report["lengths"]["max_completion_tokens_seen"] <= 1024 and report["lengths"]["max_prompt_tokens_seen"] <= 16384
for arm in "ab":
    arm_guard.check_arm_can_learn(report, arm, test_size=None, dp=1)
    assert report["unequal_reward_groups"][f"arm_{arm}"] > 0
open(f"{w}/asserted.json", "a").write(json.dumps({"check": "merge-report", "kept": report["kept"], "dropped": report["dropped"], "lengths": report["lengths"], "unequal": report["unequal_reward_groups"], "equal": report["equal_reward_groups"]}) + "\n")
print({k: report[k] for k in ("kept", "dropped", "unequal_reward_groups", "lengths")})
EOF
# Halo's offline-GRPO row path on a real arm row: the prompt and completion id spans, decoded.
"$PY" "$CHECKS" grpo-labels "$WORK/tiny" "$WORK/arms"

# 9. Offline GRPO, both arms, from the real configs through the Modal app's own pilot_spec (no warmup, no held-out
#    split, no evaluation), plus the same local deviations.
for arm in a b; do
  (cd "$RL" && "$PY" - "$RL/config/grpo_arm_$arm.yaml" "$WORK" "$arm" "$CKPT" "$GEN" <<'EOF'
import sys, yaml, modal_app
c = modal_app.pilot_spec(yaml.safe_load(open(sys.argv[1])))
w, arm, ckpt, gen = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
# The arms' LoRA layout (attention, Mamba and routed-expert projections, merged on save) runs as is: the SFT step
# above trains the same layout on the tiny model at EP=1.
c.update(model_name_or_path=ckpt, expert_parallel_size=1, dataset=[f"{gen}/arm_{arm}.jsonl"],
         gradient_accumulation_steps=2, max_prompt_length=16384, max_completion_length=1024,
         output_dir=f"{w}/grpo-{arm}", save_steps=3, dataloader_num_workers=0, attn_implementation="sdpa")
yaml.safe_dump(c, open(f"{w}/grpo-{arm}.yaml", "w"), sort_keys=False)
EOF
  )
  rm -rf "$WORK/grpo-$arm"
  (cd "$HALO" && "$HALO_VENV/bin/torchrun" --nproc_per_node=1 scripts/training/grpo/offline.py "$WORK/grpo-$arm.yaml")
done

# 10. Both arms moved away from V2 (key, shape and finiteness checked over every tensor, a missing key fails) and away
#     from each other; the routed experts moved too.
"$PY" - "$CKPT" "$WORK" "$RL" <<'EOF'
import glob, json, sys
sys.path.insert(0, sys.argv[3])
import param_check
v2, work = sys.argv[1], sys.argv[2]
arms = {arm: sorted(glob.glob(f"{work}/grpo-{arm}/checkpoint-*"), key=lambda p: int(p.rsplit("-", 1)[-1]))[-1] for arm in "ab"}
routed = lambda key: ".mixer.experts." in key
out = {}
for arm, path in arms.items():
    everything = param_check.require_change(v2, path, label=f"arm {arm} vs V2")
    experts = param_check.require_change(v2, path, select=routed, label=f"arm {arm} routed experts vs V2")
    out[f"v2_vs_{arm}"] = {"changed": everything["changed"], "of": everything["checked"], "routed_experts_changed": experts["changed"]}
between = param_check.require_change(arms["a"], arms["b"], label="arm a vs arm b")
out["a_vs_b"] = {"changed": between["changed"], "of": between["checked"]}
open(f"{work}/asserted.json", "a").write(json.dumps({"check": "grpo-arms-moved", **out}) + "\n")
print(out)
EOF
echo "--- asserted by this run ($WORK/asserted.json) ---"
cat "$WORK/asserted.json"
