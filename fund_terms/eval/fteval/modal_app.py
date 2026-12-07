"""Modal deployment for one vLLM OpenAI-compatible model server."""
import os

import modal

# These values are read by the local `modal deploy` process and transported into
# the container as a Secret. Container-only environment reads lose deploy config.
FTEVAL = {
    "FTEVAL_MODEL": os.environ.get("FTEVAL_MODEL", ""),
    "FTEVAL_REVISION": os.environ.get("FTEVAL_REVISION", ""),
    "FTEVAL_ADAPTER": os.environ.get("FTEVAL_ADAPTER", ""),
    "FTEVAL_ADAPTER_REVISION": os.environ.get("FTEVAL_ADAPTER_REVISION", ""),
    "FTEVAL_SERVED_NAME": os.environ.get("FTEVAL_SERVED_NAME", "fteval-model"),
    "FTEVAL_LORA_NAME": os.environ.get("FTEVAL_LORA_NAME", ""),
    "FTEVAL_GPU": os.environ.get("FTEVAL_GPU", "H100:1"),
    "FTEVAL_MAX_MODEL_LEN": os.environ.get("FTEVAL_MAX_MODEL_LEN", "262144"),
    # Modal web endpoints are public: vLLM rejects requests without this bearer key.
    "FTEVAL_API_KEY": os.environ.get("FTEVAL_API_KEY", ""),
}
if not FTEVAL["FTEVAL_API_KEY"]:
    raise RuntimeError("Set FTEVAL_API_KEY before deploying; the endpoint is public without it.")
GPU_COUNT = int(FTEVAL["FTEVAL_GPU"].rsplit(":", 1)[-1]) if ":" in FTEVAL["FTEVAL_GPU"] else 1

# One app per served name, so deploying another model version never replaces this one.
app = modal.App("fteval-serve-" + FTEVAL["FTEVAL_SERVED_NAME"])
cache = modal.Volume.from_name("fteval-hf-cache", create_if_missing=True)
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0")  # Halo 1.3.0's vLLM image, same as fteval reproduce.pip_install("huggingface_hub")


@app.function(
    image=image,
    gpu=FTEVAL["FTEVAL_GPU"],
    secrets=[modal.Secret.from_name("huggingface"), modal.Secret.from_dict(FTEVAL)],
    volumes={"/root/.cache/huggingface": cache},
    timeout=3600,
    scaledown_window=300,  # stop the GPU container after 5 idle minutes
    max_containers=1,
)
@modal.web_server(8000, startup_timeout=1800)
def serve():
    import subprocess
    model = os.environ["FTEVAL_MODEL"]
    revision = os.environ.get("FTEVAL_REVISION", "")
    name = os.environ.get("FTEVAL_SERVED_NAME", "fteval-model")
    command = ["vllm", "serve", model, "--host", "0.0.0.0", "--port", "8000",
               "--served-model-name", name, "--tensor-parallel-size", str(GPU_COUNT),
               "--max-model-len", os.environ.get("FTEVAL_MAX_MODEL_LEN", "262144"),
               "--enable-prefix-caching", "--async-scheduling", "--mamba-backend", "flashinfer",
               "--mamba-ssm-cache-dtype", "float16", "--reasoning-parser", "nemotron_v3",
               "--trust-remote-code", "--api-key", os.environ["FTEVAL_API_KEY"]]
    if revision:
        command += ["--revision", revision]
    adapter = os.environ.get("FTEVAL_ADAPTER", "")
    if adapter:
        from huggingface_hub import snapshot_download
        adapter_revision = os.environ.get("FTEVAL_ADAPTER_REVISION", "")
        adapter_path = snapshot_download(adapter, revision=adapter_revision or None)
        command += ["--enable-lora", "--max-lora-rank", "64", "--lora-modules", (os.environ.get("FTEVAL_LORA_NAME") or name + "-lora") + "=" + adapter_path]
    subprocess.Popen(command)


if __name__ == "__main__":
    app.deploy()
