#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Local end-to-end smoke of the Fund Terms SFT and offline GRPO frameworks on one consumer GPU, with a 17M-parameter
# random Nemotron-H (real Lightning tokenizer and chat template) and the shortest real cases. No paid compute, no
# external API: White Circle scores are faked. Checks mechanics only; the tiny model learns nothing useful.
#
# Needs: HALO_VENV (Halo 1.3.0 deps: `uv sync --frozen --no-install-package causal-conv1d --no-dev`), VLLM_VENV
# (`uv pip install vllm==0.27.1`), DATASET (dir with train.jsonl and validation.jsonl), WORK (scratch dir).
set -euo pipefail

HALO=$(cd "$(dirname "$0")/../../.." && pwd)
: "${HALO_VENV:?}" "${VLLM_VENV:?}" "${DATASET:?}" "${WORK:?}"
PY="$HALO_VENV/bin/python"
RL="$HALO/fund_terms/training/rl"
SFT="$HALO/fund_terms/training/sft"
mkdir -p "$WORK/src"

# 1. Tiny model with the pinned tokenizer.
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

# 5. Serve V2 with the Modal app's vLLM flags. Local deviations: TP=1, 16k context (the tiny config says 1024;
#    Nemotron-H attention has no position encoding), default mamba backend and sampler (flashinfer JIT needs ninja).
VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 "$VLLM_VENV/bin/vllm" serve "$CKPT" \
  --served-model-name v2-tiny --port 8011 --max-model-len 16384 --gpu-memory-utilization 0.8 --enable-prefix-caching \
  --async-scheduling --mamba-ssm-cache-dtype float16 --reasoning-parser nemotron_v3 --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder --trust-remote-code > "$WORK/vllm.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT
until curl -sf localhost:8011/v1/models >/dev/null; do kill -0 $VLLM_PID; sleep 2; done

# 6. Rollouts: one forced lookup turn, then 4 final answers per case.
rm -f "$WORK/rollouts.jsonl"*
(cd "$RL" && "$PY" collect_rollouts.py --cases "$WORK/prepared/train.jsonl" --out "$WORK/rollouts.jsonl" \
  --base-url http://localhost:8011/v1 --model v2-tiny --n-cases 8 --seed 0 --group-size 4 --max-tokens 512 \
  --revision local-tiny)
kill $VLLM_PID; wait $VLLM_PID 2>/dev/null || true

# 7. SMOKE ONLY: a random model scores 0 everywhere, and equal-reward groups train nothing, so the reference answer
#    replaces completion 0 of each group before scoring. Never do this for a real run.
"$PY" - "$WORK" <<'EOF'
import json, sys
w = sys.argv[1]
cases = {json.loads(l)["id"]: json.loads(l) for l in open(f"{w}/prepared/train.jsonl")}
with open(f"{w}/rollouts-inject.jsonl", "w") as out:
    for line in open(f"{w}/rollouts.jsonl"):
        r = json.loads(line); r["completions"][0] = cases[r["case_id"]]["messages"][1]["content"]
        out.write(json.dumps(r, ensure_ascii=False) + "\n")
EOF

# 8. Fake White Circle scores, then the two matched arm files with the rendered-length check.
(cd "$RL" && "$PY" build_groups.py prepare --rollouts "$WORK/rollouts-inject.jsonl" --out "$WORK/wc_in.jsonl")
(cd "$RL" && "$PY" build_groups.py fake-wc --in "$WORK/wc_in.jsonl" --out "$WORK/wc_scored.jsonl" --seed 0)
(cd "$RL" && "$PY" build_groups.py merge --rollouts "$WORK/rollouts-inject.jsonl" --cases "$WORK/prepared/train.jsonl" \
  --wc-scored "$WORK/wc_scored.jsonl" --out-dir "$WORK/arms" --group-size 4 --tokenizer "$CKPT" --max-prompt-tokens 16384)

# 9. Offline GRPO, both arms, from the real configs through the Modal app's own pilot_spec (no warmup, no held-out
#    split, no evaluation), plus the same local deviations.
for arm in a b; do
  (cd "$RL" && "$PY" - "$RL/config/grpo_arm_$arm.yaml" "$WORK" "$arm" "$CKPT" <<'EOF'
import sys, yaml, modal_app
c = modal_app.pilot_spec(yaml.safe_load(open(sys.argv[1])))
w, arm, ckpt = sys.argv[2], sys.argv[3], sys.argv[4]
c.update(model_name_or_path=ckpt, expert_parallel_size=1, dataset=[f"{w}/arms/arm_{arm}.jsonl"],
         gradient_accumulation_steps=2, max_prompt_length=16384, max_completion_length=1024,
         output_dir=f"{w}/grpo-{arm}", save_steps=3, dataloader_num_workers=0, attn_implementation="sdpa")
yaml.safe_dump(c, open(f"{w}/grpo-{arm}.yaml", "w"), sort_keys=False)
EOF
  )
  rm -rf "$WORK/grpo-$arm"
  (cd "$HALO" && "$HALO_VENV/bin/torchrun" --nproc_per_node=1 scripts/training/grpo/offline.py "$WORK/grpo-$arm.yaml")
done

# 10. Both arms moved away from V2, and away from each other.
"$PY" - "$CKPT" "$WORK" <<'EOF'
import glob, sys, torch
from safetensors.torch import load_file
def load(d):
    out = {}
    for f in glob.glob(f"{d}/*.safetensors"): out.update(load_file(f))
    return out
def changed(x, y): return sum(not torch.equal(x[k].float(), y[k].float()) for k in x if k in y)
v2 = load(sys.argv[1]); a, b = (load(sorted(glob.glob(f"{sys.argv[2]}/grpo-{arm}/checkpoint-*"))[-1]) for arm in "ab")
print({"v2_vs_a": changed(v2, a), "v2_vs_b": changed(v2, b), "a_vs_b": changed(a, b)})
assert changed(v2, a) and changed(v2, b) and changed(a, b)
EOF
