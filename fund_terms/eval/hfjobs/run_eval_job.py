"""Run fteval on Hugging Face Jobs: vLLM serves one model version and fteval scores it, in one GPU job.

The script uploads a small bundle (fteval code, the selected cases, eval.yaml, models.yaml) to the
private dataset repo, starts a job on the vLLM image, and the job uploads its run directory back
next to the bundle. Nothing runs on this machine except the upload.

    python3 hfjobs/run_eval_job.py --name pilot-base-10 --cases-file subsets/pilot-10.txt \
        --seeds 0 --flavor h200 --timeout 1h

--cases-file lists case IDs (one per line, '#' comments allowed) taken from --dataset.
Needs huggingface_hub >= 0.36 and a token with write access (HF_TOKEN or the cached login).
Costs paid GPU time: about $5 per hour on h200.
"""
import argparse
import json
import pathlib
import tempfile

import yaml
from huggingface_hub import HfApi, get_token

HERE = pathlib.Path(__file__).resolve().parents[1]
REPO = "gambitech/whitecircle-halo-finance-2026"
IMAGE = "vllm/vllm-openai:v0.27.1"
MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
REVISION = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"

# Runs inside the job. Same vLLM flags as fteval/modal_app.py (the model card's single-GPU recipe).
JOB_SCRIPT = r"""
set -euo pipefail
pip install -q pyyaml httpx >/dev/null
python3 -c "from huggingface_hub import snapshot_download as s; s('$REPO', repo_type='dataset', allow_patterns='$PREFIX/bundle/*', local_dir='/work')"
cd /work/$PREFIX/bundle
vllm serve $MODEL --revision $REVISION --host 127.0.0.1 --port 8000 --served-model-name served \
  --max-model-len 262144 --enable-prefix-caching --async-scheduling --mamba-backend flashinfer \
  --mamba-ssm-cache-dtype float16 --reasoning-parser nemotron_v3 --trust-remote-code > vllm.log 2>&1 &
for i in $(seq 360); do curl -sf 127.0.0.1:8000/health >/dev/null && break; sleep 5; done
curl -sf 127.0.0.1:8000/health || { tail -50 vllm.log; exit 1; }
echo "vllm ready after $((i*5)) s"
status=0
FTEVAL_HARDWARE="HF Jobs $FLAVOR, vLLM 0.27.1" python3 -m fteval run --config eval.yaml --models-file models.yaml --models $MODEL_NAME --out run || status=$?
cp vllm.log run/ || true
python3 -c "from huggingface_hub import HfApi; HfApi().upload_folder(repo_id='$REPO', repo_type='dataset', folder_path='run', path_in_repo='$PREFIX/run', commit_message='fteval job run $PREFIX')"
exit $status
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="run name, used in the repo path")
    ap.add_argument("--dataset", default="/mnt/hdd1/fund-casegen/dataset/test.jsonl")
    ap.add_argument("--cases-file", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--model-name", default="base")
    ap.add_argument("--adapter-repo"); ap.add_argument("--adapter-revision")
    ap.add_argument("--flavor", default="h200")
    ap.add_argument("--timeout", default="1h")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.adapter_repo:
        raise SystemExit("adapters are not wired into the job script yet")

    ids = [x.split("#", 1)[0].strip() for x in pathlib.Path(a.cases_file).read_text(encoding="utf-8").splitlines()]
    ids = [x for x in ids if x]
    prefix = f"fund-terms-review/fteval-jobs/{a.name}"
    with tempfile.TemporaryDirectory() as tmp:
        b = pathlib.Path(tmp)
        found = 0
        with open(a.dataset, encoding="utf-8") as src, open(b / "cases.jsonl", "w", encoding="utf-8") as dst:
            for line in src:
                if line.strip() and json.loads(line)["id"] in set(ids):
                    dst.write(line); found += 1
        if found != len(set(ids)):
            raise SystemExit(f"{len(set(ids)) - found} case IDs not found in {a.dataset}")
        (b / "eval.yaml").write_text(yaml.safe_dump({
            "dataset": "cases.jsonl", "seeds": [int(s) for s in a.seeds.split(",")],
            "sampling": {"temperature": 0.6, "top_p": 0.95, "max_tokens": a.max_tokens},
            "concurrency": a.concurrency, "baseline": a.model_name,
            "bootstrap": {"samples": 1000, "seed": 1234}}, sort_keys=False))
        (b / "models.yaml").write_text(yaml.safe_dump({"models": {a.model_name: {
            "backend": "openai", "base_url": "http://127.0.0.1:8000/v1", "served_model": "served",
            "hf_repo": MODEL, "revision": REVISION, "adapter_repo": None, "adapter_revision": None}}}, sort_keys=False))
        (b / "fteval").mkdir()
        for f in (HERE / "fteval").glob("*.py"):
            if f.name != "modal_app.py":
                (b / "fteval" / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"bundle: {found} cases, {sum(p.stat().st_size for p in b.rglob('*') if p.is_file()) >> 20} MiB -> {REPO}/{prefix}/bundle")
        if a.dry_run:
            return
        api = HfApi()
        api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=str(b), path_in_repo=prefix + "/bundle",
                          commit_message=f"fteval job bundle {a.name}")
    script = JOB_SCRIPT
    for k, v in {"$REPO": REPO, "$PREFIX": prefix, "$MODEL_NAME": a.model_name, "$MODEL": MODEL,
                 "$REVISION": REVISION, "$FLAVOR": a.flavor}.items():
        script = script.replace(k, v)
    job = HfApi().run_job(image=IMAGE, command=["bash", "-c", script], secrets={"HF_TOKEN": get_token()},
                          flavor=a.flavor, timeout=a.timeout)
    print("job", job.id, job.url if hasattr(job, "url") else "")
    print(f"results will appear at {REPO}/{prefix}/run")


if __name__ == "__main__":
    main()
