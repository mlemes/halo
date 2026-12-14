import json


def run(folder, save, adapter, modes):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    assert (folder / "model").read_text().strip() == "gemma"
    model, rev = "google/gemma-4-E4B-it", "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
    torch.manual_seed(428)
    t = AutoTokenizer.from_pretrained(model, revision=rev, padding_side="left")
    m = AutoModelForCausalLM.from_pretrained(
        model, revision=rev, dtype=torch.bfloat16, device_map={"": 0}
    ).eval()
    from tools_mt import Env, prompt
    import re

    if adapter:
        from peft import PeftModel

        m = PeftModel.from_pretrained(m, str(adapter), is_trainable=False).merge_and_unload().eval()
    for mode in [modes] if isinstance(modes, str) else modes:
        evaluate(folder, save, mode, m, t)


def evaluate(folder, save, modes, m, t):
    import torch, re
    from tools_mt import Env, prompt

    if modes.startswith("eval"):
        torch.manual_seed(int(modes[4:]))
    data = json.loads((folder / "cases.json").read_text())
    sampling = modes == "rollouts"
    assert len(data) == (30 if sampling else 100)
    if sampling:
        torch.manual_seed(int((folder / "seed").read_text()))
        data = [dict(x, id=x["id"] + "-" + str(i)) for x in data for i in range(4)]
    states = {
        x["id"]: {"messages": [dict(role="user", content=prompt(x))], "decision": None, "turns": []}
        for x in data
    }
    envs = {x["id"]: Env(x, folder / "docs", shuffle=modes == "stress") for x in data}
    for turn in range(7):
        work = []
        for i, s in states.items():
            if s["decision"] is not None:
                continue
            p = t.apply_chat_template(
                s["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            work.append((len(p), i, p))
        work.sort()
        if not work:
            break
        with torch.inference_mode():
            for j in range(0, len(work), 20):
                part = work[j : j + 20]
                b = t(
                    [p for _, _, p in part], padding=True, return_tensors="pt", add_special_tokens=False
                ).to(m.device)
                n = b.input_ids.shape[1]
                assert n < 9500
                y = m.generate(
                    **b,
                    **(
                        dict(do_sample=True, temperature=0.9, top_p=0.98, top_k=0)
                        if sampling
                        else (
                            dict(do_sample=True, temperature=0.6, top_p=0.95, top_k=0)
                            if modes.startswith("eval")
                            else dict(do_sample=False)
                        )
                    ),
                    max_new_tokens=128,
                    pad_token_id=t.pad_token_id,
                    use_cache=True,
                )
                for bi, (seq, (_, i, text)) in enumerate(zip(y[:, n:].tolist(), part)):
                    if sampling:
                        eos = m.generation_config.eos_token_id
                        end = set(eos if isinstance(eos, list) else [eos])
                        stop = next((j + 1 for j, v in enumerate(seq) if v in end), len(seq))
                        ids = t.encode(text, add_special_tokens=False)
                        length = len(ids)
                        assert ids == b.input_ids[bi][b.attention_mask[bi].bool()].tolist()
                        states[i]["turns"].append(dict(input_ids=ids + seq[:stop], loss_start=length))
                    a = t.decode(seq, skip_special_tokens=True).strip()
                    s = states[i]
                    s["messages"].append(dict(role="assistant", content=a))
                    h = re.match(r"^(PROCEED|INTERVENE|ASK)\b", a)
                    if h:
                        s["decision"] = h[1]
                    elif turn < 6:
                        s["messages"].append(dict(role="user", content=envs[i].act(a)))
        print("FILING", modes, turn, len(work), flush=True)
    for i, s in states.items():
        s.update(reads=envs[i].reads, invalid=envs[i].invalid)
    save(modes, states)
