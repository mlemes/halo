# SPDX-License-Identifier: Apache-2.0
"""Build a 17M-parameter random Nemotron-H with the pinned Lightning tokenizer and chat template (Halo test helper)."""
import sys, json
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]))
from transformers import AutoTokenizer
from tests.common import tiny_models as tm
fams = [n for n in dir(tm) if n.isupper() and isinstance(getattr(tm, n), dict) and "nemotron_h" in getattr(tm, n)]
print("dicts with nemotron_h:", fams)
fam = None
for n in fams:
    v = getattr(tm, n)["nemotron_h"]
    if isinstance(v, tm.TinyFamily): fam = v; print("using", n); break
tok = AutoTokenizer.from_pretrained("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", revision="a9904d24bcc1d289a1950fa9d2b978c47cf903b9")
out = sys.argv[1]
tm.build_tiny_family_checkpoint(fam, out, tok)
tok.save_pretrained(out)
cfg = json.load(open(out + "/config.json"))
print({k: cfg.get(k) for k in ["model_type","hidden_size","num_hidden_layers","n_routed_experts","layers_block_type","hybrid_override_pattern","vocab_size"]})
import torch
from transformers import AutoModelForCausalLM
m = AutoModelForCausalLM.from_pretrained(out)
print("params", sum(p.numel() for p in m.parameters()))
names = sorted({n.split(".")[-1] for n, _ in m.named_modules()})
print("leaf module names", names)
