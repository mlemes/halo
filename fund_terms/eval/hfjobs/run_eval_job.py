"""Run `fteval reproduce` on Hugging Face Jobs: one GPU job serves a model version with vLLM and scores it.

The script uploads the fteval code and case-ID files (a few hundred KB) to the private dataset repo,
then starts a job on the public Halo vLLM image. Inside the job, `fteval reproduce` downloads the
pinned test split and the adapter (if any), serves the model, scores it, and the job uploads the
run directory back next to the bundle. Nothing runs on this machine except the upload.

    python3 hfjobs/run_eval_job.py --name pilot-base-10 --cases subsets/pilot-10.txt --seeds 0
    python3 hfjobs/run_eval_job.py --name official-sft --version sft \
        --adapter-repo ORG/ADAPTER --adapter-revision SHA

Each job writes its own run directory. Merge versions with `fteval report` after copying their
predictions.jsonl and scores.jsonl into one directory, or run both versions in one job with --both.
Needs huggingface_hub >= 0.36 and a token with write access. Costs paid GPU time: about $5 per hour on h200.
"""
import argparse
import pathlib
import re
import shlex
import tempfile
import sys

HERE = pathlib.Path(__file__).resolve().parents[1]
REPO = "gambitech/whitecircle-halo-finance-2026"
IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0"
RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
FULL_REVISION = re.compile(r"^[0-9a-f]{40}$")
PINNED_DATASET = re.compile(r"^hf://datasets/[^/@\s]+/[^/@\s]+@[0-9a-f]{40}/[^\s]+$")

JOB_SCRIPT = r"""
set -euo pipefail
python3 -c "from huggingface_hub import snapshot_download as s; s('{repo}', repo_type='dataset', allow_patterns='{prefix}/bundle/*', local_dir='/work')"
cd /work/{prefix}/bundle
status=0
{commands}
python3 -c "from huggingface_hub import HfApi; HfApi().upload_folder(repo_id='{repo}', repo_type='dataset', folder_path='run', path_in_repo='{prefix}/run', commit_message='fteval job run {prefix}')"
exit $status
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="run name, used in the repo path")
    ap.add_argument("--version", default="base", help="model version name passed to fteval reproduce --name")
    ap.add_argument("--adapter-repo"); ap.add_argument("--adapter-revision")
    ap.add_argument("--both", action="store_true", help="score base first, then the adapter version, in one job")
    ap.add_argument("--dataset", help="dataset passed to fteval reproduce (audited data must be a pinned hf:// URL)")
    ap.add_argument("--model", help="full model repo passed to fteval reproduce (needs --revision)")
    ap.add_argument("--revision", help="immutable 40-hex full-model revision")
    ap.add_argument("--finding-schema", choices=("audited_v1",), help="finding schema passed to fteval reproduce")
    ap.add_argument("--cases", default="subsets/test-stratified-v1.txt")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--image", default=IMAGE)
    ap.add_argument("--flavor", default="h200")
    ap.add_argument("--timeout", default="1h")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not RUN_NAME.fullmatch(a.name) or ".." in a.name:
        ap.error(f"unsafe run name: {a.name!r}; use only letters, digits, '.', '_' and '-'")
    for field in (a.version, a.flavor):
        if not RUN_NAME.fullmatch(field) or ".." in field:
            ap.error("invalid version name or hardware flavor")
    if a.cases == "all" and not a.finding_schema:
        ap.error("--cases all requires the audited schema in this wrapper")
    if a.cases != "all" and (pathlib.Path(a.cases).parent != pathlib.Path("subsets") or not a.cases.endswith(".txt")):
        ap.error("--cases must identify a text file in subsets/")
    if a.adapter_repo and not a.adapter_revision:
        raise SystemExit("--adapter-revision is required with --adapter-repo")
    if a.both and not a.adapter_repo:
        raise SystemExit("--both needs --adapter-repo")
    if a.finding_schema == "audited_v1":
        sys.path.insert(0, str(HERE))
        from fteval.reproduce import DATASET  # noqa: PLC0415
        if a.dataset == DATASET:
            ap.error("the historical release does not contain audited labels")
        if not a.dataset or not PINNED_DATASET.fullmatch(a.dataset):
            ap.error("--finding-schema audited_v1 requires a pinned --dataset hf://datasets/REPO@40hex/PATH")
        if a.cases != "all":
            ap.error("--finding-schema audited_v1 requires --cases all")
    if a.model and not a.revision:
        ap.error("--revision is required with --model (pin a 40-hex commit)")
    if a.revision and not FULL_REVISION.fullmatch(a.revision):
        ap.error("--revision must be an immutable 40-hex commit")

    common = ["--out", "run", "--cases", a.cases, "--seeds", a.seeds, "--max-tokens", str(a.max_tokens), "--concurrency", str(a.concurrency)]
    if a.dataset:
        common += ["--dataset", a.dataset]
    if a.model:
        common += ["--model", a.model]
    if a.revision:
        common += ["--revision", a.revision]
    if a.finding_schema:
        common += ["--finding-schema", a.finding_schema]
    runs = []
    if a.both:
        runs.append(["--name", "base", *common])
    adapter = ["--adapter-repo", a.adapter_repo, "--adapter-revision", a.adapter_revision] if a.adapter_repo else []
    runs.append(["--name", a.version, *adapter, *common])
    commands = "\n".join("FTEVAL_HARDWARE='HF Jobs {}' python3 -m fteval reproduce {} || status=$?".format(a.flavor, shlex.join(r)) for r in runs)
    prefix = f"fund-terms-review/fteval-jobs/{a.name}"
    script = JOB_SCRIPT.format(repo=REPO, prefix=prefix, commands=commands)

    with tempfile.TemporaryDirectory() as tmp:
        b = pathlib.Path(tmp)
        for sub, pattern in (("fteval", "*.py"), ("subsets", "*.txt")):
            (b / sub).mkdir()
            for f in (HERE / sub).glob(pattern):
                if f.name != "modal_app.py":
                    (b / sub / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
        if a.cases != "all" and not (b / a.cases).exists():
            raise SystemExit(f"--cases must be 'all' or a file under subsets/: {a.cases}")
        print(f"bundle -> {REPO}/{prefix}/bundle\njob script:\n{script}")
        if a.dry_run:
            return
        from huggingface_hub import HfApi, get_token  # noqa: PLC0415
        HfApi().upload_folder(repo_id=REPO, repo_type="dataset", folder_path=str(b), path_in_repo=prefix + "/bundle",
                              commit_message=f"fteval job bundle {a.name}")
    job = HfApi().run_job(image=a.image, command=["bash", "-c", script], secrets={"HF_TOKEN": get_token()},
                          flavor=a.flavor, timeout=a.timeout)
    print("job", job.id, getattr(job, "url", ""))
    print(f"results will appear at {REPO}/{prefix}/run")


if __name__ == "__main__":
    main()
