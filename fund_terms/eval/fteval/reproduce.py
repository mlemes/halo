"""`fteval reproduce`: score one model version end to end on the machine it runs on.

It downloads the test split (pinned Hub revision) and, for a tuned version, the LoRA adapter,
starts a local vLLM server, runs `fteval run` on the frozen test subset with three seeds, writes
the report and stops the server. Run it twice into the same --out (base, then the adapter) and
the report holds both versions and their paired comparison; base answers are never regenerated.

    python3 -m fteval reproduce --name base --out runs/official
    python3 -m fteval reproduce --name sft --adapter-repo ORG/ADAPTER --adapter-revision SHA --out runs/official

It works inside the public Halo vLLM image (public.ecr.aws/whitecircle/halo:vllm-0.32.0), which has
vLLM, PyYAML, httpx and huggingface_hub. --server-cmd replaces the vLLM command (for example a
local llama.cpp server in tests), and --base-url uses an already running server instead.
"""
import argparse
import hashlib
import json
import os
import pathlib
import shlex
import signal
import subprocess
import sys
import time

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
REVISION = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
CHECKPOINTS = {
    "base": (MODEL, REVISION),
    "v6-b": ("gambitech/ft-nemotron-rl-v6-b", "5fe33dea4e156645770933c875bbdc390f5dbcfe"),
}
DATASET = "hf://datasets/gambitech/whitecircle-halo-finance-2026@4ef6fc69794dc2bbe639ec5e9a8f3f20fd713d5b/fund-terms-review/sft-2026-12-06/test.jsonl"
SUBSET = ROOT / "subsets" / "test-stratified-v1.txt"
# The model card's validated single-GPU vLLM recipe (same flags as fteval/modal_app.py).
VLLM_FLAGS = ["--max-model-len", "262144", "--enable-prefix-caching", "--async-scheduling",
              "--mamba-backend", "flashinfer", "--mamba-ssm-cache-dtype", "float16",
              "--reasoning-parser", "nemotron_v3", "--trust-remote-code"]


def resolve_dataset(spec):
    """A local path, or hf://datasets/REPO@REVISION/PATH downloaded with huggingface_hub."""
    if not spec.startswith("hf://"):
        return pathlib.Path(spec).resolve()
    rest = spec[len("hf://"):]
    repo_type = "dataset" if rest.startswith("datasets/") else "model"
    rest = rest.split("/", 1)[1] if repo_type == "dataset" else rest
    owner, name_rev, path = rest.split("/", 2)
    name, _, revision = name_rev.partition("@")
    from huggingface_hub import hf_hub_download
    return pathlib.Path(hf_hub_download(f"{owner}/{name}", path, repo_type=repo_type, revision=revision or None))


def subset_header(path):
    header = {}
    for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        if not line.startswith("#"):
            break
        key, _, value = line[1:].partition(":")
        header[key.strip()] = value.strip().split()[0] if value.strip() else ""
    return header


def sha256(path):
    d = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            d.update(block)
    return d.hexdigest()


def adapter_path(args):
    if args.adapter_path:
        return pathlib.Path(args.adapter_path).resolve()
    if args.adapter_repo:
        if not args.adapter_revision:
            raise ValueError("--adapter-revision is required with --adapter-repo (pin a commit)")
        from huggingface_hub import snapshot_download
        return pathlib.Path(snapshot_download(args.adapter_repo, revision=args.adapter_revision))
    return None


def vllm_command(args, adapter, port):
    cmd = ["vllm", "serve", args.model, "--revision", args.revision, "--host", "127.0.0.1", "--port", str(port),
           "--served-model-name", "base" if adapter is not None else args.served_model, *VLLM_FLAGS]
    if adapter is not None:
        rank = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8")).get("r", 64)
        cmd += ["--enable-lora", "--max-lora-rank", str(max(int(rank), 8)), "--lora-modules", f"{args.name}={adapter}"]
    return cmd + shlex.split(args.extra_vllm_args or "")


def is_file(value):
    """Whether ``value`` names a file; a literal template too long or malformed for a path is text, not a file."""
    try:
        return pathlib.Path(value).is_file()
    except (OSError, ValueError):
        return False


def extra_args_identity(extra):
    """The extra vLLM args as given, and the ``--chat-template`` they name (a file, or a literal template)."""
    tokens = shlex.split(extra or "")
    template = None
    for i, token in enumerate(tokens):
        if token == "--chat-template" and i + 1 < len(tokens):
            template = tokens[i + 1]
        elif token.startswith("--chat-template="):
            template = token.split("=", 1)[1]
    if template is not None and is_file(template):
        template = str(pathlib.Path(template).resolve())
    return {"extra_vllm_args": extra or None, "chat_template": template}


def wait_ready(base_url, proc, timeout, served, headers=None):
    """Wait for the authenticated model list and verify the requested alias before scoring."""
    import httpx
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"model server exited with code {proc.returncode}; see server.log")
        try:
            response = httpx.get(base_url.rstrip("/") + "/models", headers=headers or {}, timeout=5)
        except httpx.TransportError:
            response = None
        if response is not None:
            if response.status_code == 200:
                aliases = {row["id"] for row in response.json()["data"]}
                if served not in aliases:
                    raise ValueError(f"server does not list requested model {served!r} in /models")
                return
            if 400 <= response.status_code < 500:
                response.raise_for_status()
        time.sleep(5)
    raise RuntimeError(f"model server not ready after {timeout} s; see server.log")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fteval reproduce")
    ap.add_argument("--checkpoint", choices=CHECKPOINTS, help="select a pinned competition model, revision and alias")
    ap.add_argument("--name", help="model version name in the report (base for the untuned model)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model")
    ap.add_argument("--revision")
    ap.add_argument("--adapter-repo"); ap.add_argument("--adapter-revision"); ap.add_argument("--adapter-path")
    ap.add_argument("--dataset", default=DATASET, help="local path or hf://datasets/REPO@REVISION/PATH")
    ap.add_argument("--cases", default=str(SUBSET), help="case-ID file (its dataset_sha256 header is checked), or 'all' for every case, e.g. fresh items")
    ap.add_argument("--finding-schema", choices=("audited_v1",), help="audited finding types; requires an explicit non-legacy --dataset and --cases all")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--temperature", type=float, default=0.6); ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--server-cmd", help="replace the vLLM command; {port} is substituted; must serve --served-model")
    ap.add_argument("--served-model", help="model name the server answers to (default: --name)")
    ap.add_argument("--base-url", help="use a running OpenAI-compatible server; no server is started")
    ap.add_argument("--extra-vllm-args", help="appended to the vLLM command, e.g. '--tensor-parallel-size 2'")
    ap.add_argument("--omit-chat-template-kwargs", action="store_true", help="send no chat_template_kwargs (for a server whose template or API rejects it); the default is thinking off, and an entry already in config/models.yaml keeps its own value")
    ap.add_argument("--ready-timeout", type=int, default=3600)
    ap.add_argument("--allow-dataset-mismatch", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and the server command; start nothing")
    args = ap.parse_args(argv)
    if args.checkpoint:
        if any(value is not None for value in (args.model, args.name, args.revision, args.served_model,
                                               args.adapter_repo, args.adapter_path, args.adapter_revision)):
            ap.error("--checkpoint cannot be combined with model, name, revision, alias or adapter overrides")
        args.name = args.checkpoint
        args.model, args.revision = CHECKPOINTS[args.checkpoint]
    else:
        args.name = args.name or "base"
        args.model = args.model or MODEL
        args.revision = args.revision or REVISION
    args.served_model = args.served_model or args.name
    if args.finding_schema == "audited_v1":
        if not args.dataset or args.dataset == DATASET:
            raise ValueError("--finding-schema audited_v1 requires an explicit --dataset, not the legacy default data")
        if args.cases != "all":
            raise ValueError("--finding-schema audited_v1 requires --cases all (fresh items)")

    out = pathlib.Path(args.out).resolve(); cfg = out / "config"
    adapter = adapter_path(args)
    if adapter is not None and args.name == "base":
        raise ValueError("give the tuned version its own --name (for example sft)")
    served = args.served_model
    base_url = args.base_url or f"http://127.0.0.1:{args.port}/v1"
    if args.base_url:
        server = None
    elif args.server_cmd:
        server = shlex.split(args.server_cmd.replace("{port}", str(args.port)))
    else:
        server = vllm_command(args, adapter, args.port)
    if args.dry_run:
        print("server:", "(none, using " + base_url + ")" if server is None else shlex.join(server))
        print("dataset:", args.dataset); print("cases:", args.cases); print("served model:", served)
        print("finding schema:", args.finding_schema or "legacy")  # noqa: T201
        return 0

    dataset = resolve_dataset(args.dataset)
    want = subset_header(args.cases).get("dataset_sha256") if args.cases != "all" else None
    if want:
        got = sha256(dataset)
        if got != want and not args.allow_dataset_mismatch:
            raise ValueError(f"dataset SHA-256 {got} does not match the case file header {want}")
    cfg.mkdir(parents=True, exist_ok=True)
    previous = {f: (cfg / f).read_bytes() if (cfg / f).exists() else None for f in ("eval.yaml", "models.yaml")}
    settings = {
        "dataset": str(dataset), "filter": {"case_ids": str(pathlib.Path(args.cases).resolve())} if args.cases != "all" else {},
        "seeds": [int(s) for s in args.seeds.split(",")],
        "sampling": {"temperature": args.temperature, "top_p": args.top_p, "max_tokens": args.max_tokens},
        "concurrency": args.concurrency, "baseline": "base", "bootstrap": {"samples": 1000, "seed": 1234}}
    if args.finding_schema:
        settings["finding_schema"] = args.finding_schema
    (cfg / "eval.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
    models_file = cfg / "models.yaml"
    models = (yaml.safe_load(models_file.read_text()) or {}).get("models", {}) if models_file.exists() else {}
    # An entry from an earlier call keeps what this call does not set (chat_template_kwargs, null meaning "omit", and
    # api_key_env), so a second call never changes how the first version was generated.
    entry = dict(models.get(args.name) or {})
    entry.update({"backend": "openai", "base_url": base_url, "served_model": served,
                  "hf_repo": args.model, "revision": args.revision,
                  "adapter_repo": args.adapter_repo or (str(adapter) if adapter else None),
                  "adapter_revision": args.adapter_revision})
    # How the server was started is part of the model's identity: the extra args and the chat template's content.
    for key, value in extra_args_identity(args.extra_vllm_args).items():
        if value is None: entry.pop(key, None)
        else: entry[key] = value
    if args.omit_chat_template_kwargs:
        entry["chat_template_kwargs"] = None
    models[args.name] = entry
    models_file.write_text(yaml.safe_dump({"models": models}, sort_keys=False))
    run_args = argparse.Namespace(config=str(cfg / "eval.yaml"), models_file=str(models_file), models=args.name, out=str(out))
    from . import __main__ as cli
    try:
        cli.prepare(run_args)  # refuses a run whose identity differs from the one in --out, before the server starts
    except ValueError:
        for f, data in previous.items():  # a refused call leaves the saved configuration as it was
            if data is None: (cfg / f).unlink()
            else: (cfg / f).write_bytes(data)
        raise

    if not os.environ.get("FTEVAL_HARDWARE"):
        try:
            gpus = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.split("\n")
            gpus = [g.strip() for g in gpus if g.strip()]
            os.environ["FTEVAL_HARDWARE"] = f"{len(gpus)}x {gpus[0]}" if gpus else "unknown"
        except (OSError, subprocess.SubprocessError):
            os.environ["FTEVAL_HARDWARE"] = "unknown"
    proc = None
    try:
        if server is not None:
            log = open(out / f"server-{args.name}.log", "w")
            print("starting:", shlex.join(server), flush=True)
            proc = subprocess.Popen(server, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        key = os.getenv(entry["api_key_env"], "") if entry.get("api_key_env") else ""
        wait_ready(base_url, proc, args.ready_timeout, served, {"Authorization": "Bearer " + key} if key else None)
        print("server ready; scoring", flush=True)
        cli.run(run_args)
    finally:
        if proc is not None and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
    print(f"report: {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
