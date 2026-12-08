"""Upload one SFT checkpoint from the ``ft-sft-checkpoints`` Modal volume to a private Hugging Face model repo.

Runs on a small CPU container that mounts the volume read-only, so the ~59 GiB of merged weights never pass through
the local machine. The token comes from the ``huggingface`` Modal secret and needs write access to the target
namespace.

    modal run fund_terms/training/sft/push_checkpoint.py \
        --checkpoint lora-v1/20261208T045310Z-510fc880/checkpoint-75 \
        --repo-id gambitech/ft-nemotron-sft-v2

The repo is created private if it does not exist. Prints the commit URL and SHA, which are the provenance to record.
"""
from __future__ import annotations

import modal

app = modal.App("ft-sft-push-checkpoint")
checkpoints = modal.Volume.from_name("ft-sft-checkpoints")
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub[hf_xet]==1.33.0")


@app.function(
    image=image,
    volumes={"/checkpoints": checkpoints.read_only()},
    secrets=[modal.Secret.from_name("huggingface")],
    cpu=4,
    memory=8192,
    timeout=4 * 3600,
)
def push(checkpoint: str, repo_id: str, private: bool = True) -> dict:
    from pathlib import Path

    from huggingface_hub import HfApi

    folder = Path("/checkpoints") / checkpoint
    if not (folder / "model.safetensors.index.json").is_file():
        raise FileNotFoundError(f"{folder} has no model.safetensors.index.json")
    size = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
    print(f"uploading {folder} ({size / 2**30:.1f} GiB) to {repo_id} (private={private})", flush=True)
    api = HfApi()
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    info = api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(folder),
        commit_message=f"Upload {checkpoint}",
    )
    return {"repo_id": repo_id, "commit_url": info.commit_url, "oid": info.oid, "bytes": size}


@app.local_entrypoint()
def main(checkpoint: str, repo_id: str, public: bool = False) -> None:
    print(push.remote(checkpoint, repo_id, private=not public))
