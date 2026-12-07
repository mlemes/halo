# SPDX-License-Identifier: Apache-2.0
"""Build a tiny random Nemotron-H of Lightning's shape with the pinned Lightning tokenizer and chat template.

The model is Halo's ``TINY_NEMOTRON_H_NO_LATENT_FAMILY`` (``tests/common/tiny_models.py``): "Nemotron 3.5 Lightning's
shape: no latent, so the wire and the experts run at the hidden state's width". The latent variant has ``moe_latent_size``
set and extra projections Lightning does not have; this script refuses a config that sets it.
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from tests.common import tiny_models as tm  # noqa: E402

TOKENIZER = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
TOKENIZER_REVISION = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"

tok = AutoTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION)
out = sys.argv[1]
tm.build_tiny_family_checkpoint(tm.TINY_NEMOTRON_H_NO_LATENT_FAMILY, out, tok)
tok.save_pretrained(out)
cfg = json.load(open(out + "/config.json"))
assert cfg.get("moe_latent_size") is None, f"the tiny model must have no latent projections: {cfg.get('moe_latent_size')}"
model = AutoModelForCausalLM.from_pretrained(out)
latent = [name for name, _ in model.named_parameters() if "latent" in name]
assert not latent, f"latent projections in a no-latent family: {latent[:3]}"
print(
    json.dumps(
        {
            "family": "TINY_NEMOTRON_H_NO_LATENT_FAMILY",
            "model_type": cfg["model_type"],
            "moe_latent_size": cfg.get("moe_latent_size"),
            "layers_block_type": cfg.get("layers_block_type"),
            "n_routed_experts": cfg.get("n_routed_experts"),
            "params": sum(p.numel() for p in model.parameters()),
        }
    )
)
