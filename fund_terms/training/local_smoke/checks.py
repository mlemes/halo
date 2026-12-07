# SPDX-License-Identifier: Apache-2.0
"""Assertions of the local smoke run (called by run_local_smoke.sh). Each subcommand prints one JSON line of what it
asserted and appends it to ``$WORK/asserted.json``; a failed assertion exits non-zero.

    checks.py experts      <base-dir> <v2-dir>
    checks.py sft-labels   <tiny-dir> <sft-local.yaml> <train.jsonl>
    checks.py grpo-labels  <tiny-dir> <arms-dir>
    checks.py near-miss    <cases.jsonl>
"""
import importlib.util
import json
import os
import pathlib
import sys

HALO = pathlib.Path(__file__).resolve().parents[3]
RL = HALO / "fund_terms" / "training" / "rl"
for path in (HALO, RL):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def record(name: str, facts: dict) -> None:
    line = json.dumps({"check": name, **facts}, ensure_ascii=False)
    print(line)
    work = os.environ.get("WORK")
    if work:
        with open(pathlib.Path(work) / "asserted.json", "a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def routed_expert(key: str) -> bool:
    """A routed expert's tensor (``mixer.experts.N.up_proj``); the shared expert is ``mixer.shared_experts``."""
    return ".mixer.experts." in key


def experts(base: str, v2: str) -> None:
    """The V2 export holds every routed-expert tensor of the base with its shape, finite, and some of them moved."""
    import param_check

    config = json.loads((pathlib.Path(base) / "config.json").read_text(encoding="utf-8"))
    moe_layers = sum(1 for kind in config["layers_block_type"] if kind == "moe")
    expected = moe_layers * config["n_routed_experts"] * 2  # up_proj and down_proj of each routed expert
    report = param_check.require_change(base, v2, select=routed_expert, label="routed experts, base vs V2")
    assert report["checked"] == expected, f"checked {report['checked']} routed-expert tensors, config implies {expected}"
    record("routed-experts", {"tensors": report["checked"], "changed": report["changed"], "unchanged": report["unchanged"]})


def _rows(path: str, n: int = 1) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line, _ in zip(handle, range(n), strict=False)]


def sft_labels(tiny: str, sft_yaml: str, train_jsonl: str) -> None:
    """Halo's SFT row path and completion-only collator on one real row: the decoded supervised span is the answer."""
    import yaml
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    from halo.data.collators.factory import select_data_collator
    from halo.data.pipeline.text_rows import build_chat_row_processor
    from halo.data.turn_markers import resolve_eos_token_ids

    spec = yaml.safe_load(open(sft_yaml, encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(tiny)
    hf_config, generation_config = AutoConfig.from_pretrained(tiny), GenerationConfig.from_pretrained(tiny)
    eos = resolve_eos_token_ids(tokenizer, hf_config, generation_config)
    template = spec["assistant_message_template"]
    process = build_chat_row_processor(
        tokenizer, spec["max_length"], spec["conversation_field"], eos_token_ids=eos
    )
    # the first row that carries a finding, so the span holds a real edit, not just an approval
    row = next(r for r in _rows(train_jsonl, 10**6) if json.loads(r["messages"][1]["content"])["findings"])
    gold = row["messages"][1]["content"]
    tokenized = process({spec["conversation_field"]: row["messages"]})
    collator = select_data_collator(
        tokenizer,
        train_on_completions_only=spec.get("train_on_completions_only", True),
        assistant_message_template=template,
        model_config=hf_config,
        generation_config=generation_config,
    )
    batch = collator([tokenized])
    labels = batch["labels"][0].tolist()
    ids = batch["input_ids"][0].tolist()
    supervised = [token for token, label in zip(ids, labels, strict=True) if label != -100]
    assert all(label in (-100, token) for token, label in zip(ids, labels, strict=True)), "a label differs from its input id"
    # contiguous: the supervised tokens form one span
    positions = [i for i, label in enumerate(labels) if label != -100]
    assert positions == list(range(positions[0], positions[-1] + 1)), "supervised tokens are not one span"
    decoded = tokenizer.decode(supervised)
    prompt = row["messages"][0]["content"]
    assert gold.strip() in decoded, "the gold answer is not inside the decoded supervised span"
    assert prompt[:300] not in decoded and "[DOCUMENT" not in decoded and "[REGULATORY" not in decoded, "prompt text is supervised"
    # Halo's padded span policy supervises the assistant header too (``include_marker``), so the span is the header, the
    # empty think block the template writes, the answer and the turn end: nothing of the prompt.
    wrapper = decoded.replace(gold.strip(), "")
    assert "".join(wrapper.split()) == "".join((template + "<think></think><|im_end|>").split()), f"supervised text: {wrapper!r}"
    record(
        "sft-labels",
        {"sequence_tokens": len(ids), "supervised_tokens": len(supervised), "wrapper_text": wrapper.strip(), "case": row["id"]},
    )


def _load_offline_module():
    spec = importlib.util.spec_from_file_location("offline_grpo_script", HALO / "scripts" / "training" / "grpo" / "offline.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def grpo_labels(tiny: str, arms: str) -> None:
    """Halo's offline-GRPO row path on a real tool history: completion ids decode to the final answer alone."""
    import yaml
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    from halo.data.pipeline.prompt_completion import tokenize_prompt_completions
    from halo.data.turn_markers import resolve_eos_token_ids

    offline = _load_offline_module()
    tokenizer = AutoTokenizer.from_pretrained(tiny)
    eos = resolve_eos_token_ids(tokenizer, AutoConfig.from_pretrained(tiny), GenerationConfig.from_pretrained(tiny))
    arm = yaml.safe_load((RL / "config" / "grpo_arm_a.yaml").read_text(encoding="utf-8"))
    row = _rows(str(pathlib.Path(arms) / "arm_a.jsonl"))[0]
    finals = [completion[0]["content"] for completion in row["completions"]]
    tool_reply = next(message["content"] for message in row["prompt"] if message["role"] == "tool")
    call = next(m for m in row["prompt"] if m.get("tool_calls"))["tool_calls"][0]["function"]
    assert [m["role"] for m in row["prompt"]] == ["user", "assistant", "tool"], "not a lookup history"
    rendered = offline.render_offline_grpo_row(
        {**row, "prompt": row["prompt"], "completions": row["completions"]}, tokenizer, arm["tools_field"], None
    )
    prompt_ids, completion_ids = tokenize_prompt_completions(
        rendered["prompt"],
        rendered["completions"],
        tokenizer,
        max_prompt_length=None,
        max_completion_length=arm["max_completion_length"],
        truncation_mode="keep_end",
        joint_boundary=False,
        eos_token_ids=eos,
    )
    prompt_text = tokenizer.decode(prompt_ids)
    assert tool_reply in prompt_text and call["name"] in prompt_text, "the lookup call and reply are not in the prompt side"
    assert "lookup" in prompt_text and row["tools"][0]["function"]["name"] in prompt_text, "tools are not declared"
    for final, ids in zip(finals, completion_ids, strict=True):
        text = tokenizer.decode(ids)
        assert final.strip() in text, "a completion's ids do not decode to its final answer"
        assert tool_reply not in text and call["name"] not in text.replace(final, ""), "history leaked into the completion span"
        assert "[REGULATORY" not in text and "[DOCUMENT" not in text, "prompt text inside the completion span"
        wrapper = text.replace(final.strip(), "")
        assert "".join(wrapper.split()) == "<|im_start|>assistant<think></think><|im_end|>", f"completion wrapper {wrapper!r}"
        assert text.count(final.strip()) == 1
    for final in finals:
        assert final.strip() not in prompt_text, "a final answer sits in the prompt side"
    record(
        "grpo-labels",
        {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": [len(ids) for ids in completion_ids],
            "history": [m["role"] for m in row["prompt"]],
        },
    )


def near_miss(cases_jsonl: str) -> None:
    """Reward discrimination through ``task_score.score_case_completions``, on real cases (not the injected answer):
    the gold scores 1, a near miss strictly between, a worsening edit and a wrong verdict 0."""
    import copy

    import task_score

    cases = _rows(cases_jsonl, 10**6)
    conflict = next(c for c in cases if task_score.case_gold(c)["overall"] == "not_approvable"
                    and any(f["type"] == "conflict" and f["edit"] and f["edit"]["replacement_span"] for f in task_score.case_gold(c)["findings"]))
    gold = task_score.case_gold(conflict)
    spurious = {**gold["findings"][0], "provision_ids": ["not-a-provision"], "clause_id": "INVENTED"}
    near = {**gold, "findings": [*gold["findings"], spurious]}
    worse = copy.deepcopy(gold)
    for finding in worse["findings"]:
        if finding["type"] == "conflict" and finding["edit"]:
            finding["edit"]["replacement_span"] = finding["edit"]["current_span"] + " e mais isso piora a situação 99999"
    wrong = {"overall": "approvable", "findings": []}
    scores = task_score.score_case_completions([json.dumps(x, ensure_ascii=False) for x in (gold, near, worse, wrong)], conflict)
    assert scores[0] == 1.0, scores
    assert 0.0 < scores[1] < 1.0, f"near miss should land strictly between: {scores}"
    assert scores[2] < scores[1] and scores[3] == 0.0, scores
    record("near-miss", {"case": conflict["id"], "gold": scores[0], "near_miss": scores[1], "worsening_edit": scores[2], "wrong_verdict": scores[3]})


COMMANDS = {"experts": (experts, 2), "sft-labels": (sft_labels, 3), "grpo-labels": (grpo_labels, 2), "near-miss": (near_miss, 1)}

if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else ""
    if name not in COMMANDS or len(sys.argv) != 2 + COMMANDS[name][1]:
        raise SystemExit(__doc__)
    COMMANDS[name][0](*sys.argv[2:])
