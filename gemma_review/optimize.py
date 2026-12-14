"""Per-turn offline GRPO with the Halo loss. Only sampled assistant tokens receive gradients."""

import json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from halo.trainers.grpo.objective.advantages import compute_group_advantages
from halo.trainers.grpo.objective.offline_loss import offline_token_objective, clamp_negative_advantage_logps

MODEL = "google/gemma-4-E4B-it"
REV = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"


def log(*args):
    print(*args, flush=True)


def grouped(folder):
    """One group per original RL start. Uniform weight per trajectory and per group."""
    import json, gzip, math

    groups = []
    with gzip.open(folder / "groups.jsonl.gz", "rt") as f:
        for line in f:
            episodes = json.loads(line)["episodes"]
            assert len(episodes) == 4
            scores = [q["reward"] for q in episodes]
            assert 0 <= min(scores) < max(scores) <= 1
            advantages = compute_group_advantages(scores, "z_norm", 0.0)
            group = []
            for q, advantage in zip(episodes, advantages, strict=True):
                n = sum(len(t["input_ids"]) - t["loss_start"] for t in q["turns"])
                assert n > 0
                for idx, t in enumerate(q["turns"]):
                    portion = 0.5 if idx == len(q["turns"]) - 1 else 0.5 / (len(q["turns"]) - 1)
                    x, j = t["input_ids"], t["loss_start"]
                    assert 0 < j < len(x) <= 6144
                    group.append(dict(x=x, j=j, a=advantage, weight=portion / (4 * (len(x) - j))))
            assert abs(sum(t["a"] * t["weight"] * (len(t["x"]) - t["j"]) for t in group)) < 1e-5
            groups.append(group)
    assert len(groups) >= 12
    return groups


def batches(group):
    batch = []
    for t in sorted(group, key=lambda r: len(r["x"])):
        if batch and ((len(batch) + 1) * len(t["x"]) > 8192 or len(batch) >= 6):
            yield batch
            batch = []
        batch.append(t)
    if batch:
        yield batch


def logp(net, batch):
    import torch
    import torch.nn.functional as F

    length = max(len(t["x"]) for t in batch)
    x = []
    ixs = []
    cols = []
    y = []
    for i, t in enumerate(batch):
        ids, j = t["x"], t["j"]
        x.append(ids + [0] * (length - len(ids)))
        ixs.extend([i] * (len(ids) - j))
        cols.extend(range(j - 1, len(ids) - 1))
        y.extend(ids[j:])
    tensor = lambda a: torch.tensor(a, device=net.device)
    # Right padding is outside every scored causal prefix. Native head applies Gemma softcap.
    positions, back = torch.unique(tensor(cols), sorted=True, return_inverse=True)
    pred = net(input_ids=tensor(x), use_cache=False, logits_to_keep=positions).logits
    assert pred.shape[1] == len(positions)
    logits = pred[tensor(ixs), back].float()
    return -F.cross_entropy(logits, tensor(y), reduction="none")


def objective(lp, old, adv, weights):
    import torch

    raw = lp[:, None]
    floored = clamp_negative_advantage_logps(raw, adv, -6.0)
    loss, stats = offline_token_objective(
        floored,
        raw,
        adv,
        policy_gradient_formulation="reinforce",
        beta=0.04,
        ref_logps=old[:, None],
        ref_logps_unclamped=old[:, None],
    )
    return (
        (loss.flatten() * weights).sum(),
        (stats["kl"].detach().flatten() * weights).sum(),
        ((floored != raw).detach().flatten() * weights).sum(),
    )


def train(model, t, folder, save):
    import torch, math, gc
    from peft import PeftModel

    m = PeftModel.from_pretrained(model, str(folder / "initial"), is_trainable=True)
    net = m.get_base_model()
    params = [p for p in m.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params) > 0 and all(
        "lora_" in n for n, p in m.named_parameters() if p.requires_grad
    )
    groups = grouped(folder)
    steps = [groups[i : i + 2] for i in range(0, len(groups), 2)]
    turns = [t for g in groups for t in g]
    info = dict(
        model=MODEL,
        revision=REV,
        seed=428,
        epochs=1,
        groups=len(groups),
        parameters=sum(p.numel() for p in params),
        steps=len(steps),
        turns=len(turns),
        targets=sum(len(r["x"]) - r["j"] for r in turns),
        history=[],
    )
    log("training", "reference", len(groups), len(turns))
    # Freeze the exact pilot before any updates. Match the right-padding and batch layout.
    m.eval()
    with torch.no_grad():
        for i, step in enumerate(steps):
            for batch in batches(sum(step, [])):
                sizes = [len(r["x"]) - r["j"] for r in batch]
                for rec, probs in zip(batch, logp(net, batch).split(sizes), strict=True):
                    rec["old"] = probs.detach().clone()
            if i % 10 == 0:
                log("training", "reference", i, len(steps))
    m.eval()  # Gradients stay enabled. Disable LoRA dropout for exact policy replay.
    assert not any(
        isinstance(layer, torch.nn.Dropout) and layer.p > 0 and layer.training for layer in m.modules()
    )
    opt = torch.optim.AdamW(params, lr=1e-5, weight_decay=0.0, fused=True)
    log("training", "begin", len(steps))
    for k, step in enumerate(steps, 1):
        lr = 1e-5 * min(1.0, k / 3) * (0.65 + 0.35 * math.cos(math.pi * (k - 1) / max(1, len(steps) - 1)))
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        total = torch.zeros(3, device=net.device)
        for batch in batches(sum(step, [])):
            lp = logp(net, batch)
            old = torch.cat([r["old"] for r in batch])
            adv, weights = [
                torch.cat([torch.full_like(r["old"], r[key]) for r in batch]) for key in ("a", "weight")
            ]
            loss, kl, clip = objective(lp, old, adv, weights / len(step))
            loss.backward()
            total += torch.stack([loss.detach(), kl, clip])
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        lossval, klval, clipval = total.tolist()
        assert all(math.isfinite(v) for v in (lossval, klval, clipval))
        if k == 1:
            assert klval < 0.01
        if klval > 0.12 and k > 1:
            log("early stop", "kl", k, klval)
            info["stopped_kl"] = klval
            break
        opt.step()
        info["history"].append(dict(step=k, lr=lr, loss=lossval, kl=klval, floored=clipval, norm=float(norm)))
        if k % 5 == 0 or k in (1, len(steps)):
            log("training", k, round(lossval, 6), round(klval, 6), round(clipval, 4))
    info["planned_steps"] = len(steps)
    info["steps"] = len(info["history"])
    assert info["steps"] > 0
    del opt, params, loss
    m.zero_grad(set_to_none=True)
    m.eval()

    m.save_pretrained(folder / "adapter", safe_serialization=True)
    print("METRICS", json.dumps(info), flush=True)


if __name__ == "__main__":
    torch.manual_seed(428)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REV, dtype=torch.bfloat16, device_map={"": 0}
    )
    train(model, None, Path(__file__).resolve().parent, None)
