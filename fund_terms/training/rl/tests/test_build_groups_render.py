# SPDX-License-Identifier: Apache-2.0
"""Lengths come from Halo's own offline-GRPO path (review round 2, M1-M3): prompt rendered without a generation
prompt, completion = render(prompt + completion) minus render(prompt), blank tool arguments read as no arguments."""
import json

import pytest

import build_groups as bg
from lookup_tool import TOOL_SCHEMA

transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

# One token per whitespace word; the template writes tool-call arguments with .items() (as Nemotron-H's does, so a
# JSON string raises) and an empty system turn when none is given.
TEMPLATE = (
    "{%- if messages[0]['role'] != 'system' -%}SYS EMPTY END\n{%- endif -%}"
    "{%- if tools %}TOOLS {{ tools | length }} END\n{%- endif -%}"
    "{%- for m in messages -%}"
    "{{ m['role'] | upper }} {{ m['content'] or '' }}"
    "{%- if m.tool_calls -%}{%- for c in m.tool_calls -%} CALL {{ c.function.name }}"
    "{%- for k, v in c.function.arguments.items() %} ARG {{ k }} {{ v }}{%- endfor -%}{%- endfor -%}{%- endif %} END\n"
    "{%- endfor -%}"
    "{%- if add_generation_prompt %}ASSISTANT GEN\n{%- endif -%}"
)


@pytest.fixture
def halo_dir(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"[UNK]": 0, "<eos>": 1}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", eos_token="<eos>")
    fast.chat_template = TEMPLATE
    fast.save_pretrained(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "gpt2", "eos_token_id": 1}), encoding="utf-8")
    return str(tmp_path)


def prompt_with(arguments):
    return [
        {"role": "user", "content": "alpha beta"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": arguments}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "gamma"},
    ]


def test_prompt_has_no_generation_prompt_and_completion_is_full_minus_prompt(halo_dir):
    measure = bg.halo_measurer(halo_dir)
    prompt_tokens, completion_tokens = measure(prompt_with(json.dumps({"id": "x"})), ["one two three", "four"], [TOOL_SCHEMA])
    # Halo's prompt render stops after the tool turn (no "ASSISTANT GEN"), the completion carries the assistant turn.
    from halo.data.chat_render import render_chat_template

    tokenizer = transformers.AutoTokenizer.from_pretrained(halo_dir)
    text = render_chat_template(tokenizer, prompt_with(json.dumps({"id": "x"})), tools=[TOOL_SCHEMA])
    assert "ASSISTANT GEN" not in text
    assert prompt_tokens == len(tokenizer(text, add_special_tokens=False)["input_ids"])
    # "ASSISTANT one two three END" = 5 tokens (the model's EOS is not appended: the template ends the turn itself)
    assert completion_tokens[1] == completion_tokens[0] - 2 and completion_tokens[0] >= 5


def test_completion_is_not_rendered_alone(halo_dir):
    """Rendered alone a completion would gain an empty system turn; the full-minus-prompt split does not."""
    measure = bg.halo_measurer(halo_dir)
    _, (n,) = measure(prompt_with(json.dumps({"id": "x"})), ["one"], [TOOL_SCHEMA])
    tokenizer = transformers.AutoTokenizer.from_pretrained(halo_dir)
    alone = tokenizer.apply_chat_template([{"role": "assistant", "content": "one"}], tokenize=True)
    alone = alone["input_ids"] if isinstance(alone, dict) or hasattr(alone, "keys") else alone
    assert n < len(alone)


@pytest.mark.parametrize("arguments", ["", "   "])
def test_blank_string_arguments_render_as_no_arguments(halo_dir, arguments):
    measure = bg.halo_measurer(halo_dir)
    prompt_tokens, _ = measure(prompt_with(arguments), ["one"], [TOOL_SCHEMA])
    assert prompt_tokens > 0


def test_non_object_arguments_still_raise_like_halo(halo_dir):
    with pytest.raises(ValueError, match="not a JSON object"):
        bg.halo_measurer(halo_dir)(prompt_with("not json"), ["one"], [TOOL_SCHEMA])
