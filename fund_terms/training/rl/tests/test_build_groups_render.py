# SPDX-License-Identifier: Apache-2.0
"""Lengths come from Halo's own offline-GRPO path (review round 2, M1-M3): prompt rendered without a generation
prompt, completion = render(prompt + completion) minus render(prompt), and no tool declaration in either."""
import json

import pytest

import build_groups as bg

transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

# One token per whitespace word; the template writes an empty system turn when none is given, and a tool section only
# when the template is handed one.
TEMPLATE = (
    "{%- if messages[0]['role'] != 'system' -%}SYS EMPTY END\n{%- endif -%}"
    "{%- if tools %}TOOLS {{ tools | length }} END\n{%- endif -%}"
    "{%- for m in messages -%}"
    "{{ m['role'] | upper }} {{ m['content'] or '' }}{%- if m.tool_calls -%} CALL{%- endif %} END\n"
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


def prompt_with():
    return [{"role": "user", "content": "alpha beta"}]


def test_prompt_has_no_generation_prompt_and_completion_is_full_minus_prompt(halo_dir):
    measure = bg.halo_measurer(halo_dir)
    prompt_tokens, completion_tokens = measure(prompt_with(), ["one two three", "four"])
    # Halo's prompt render stops after the user turn (no "ASSISTANT GEN"), the completion carries the assistant turn.
    from halo.data.chat_render import render_chat_template

    tokenizer = transformers.AutoTokenizer.from_pretrained(halo_dir)
    text = render_chat_template(tokenizer, prompt_with(), tools=[])
    assert "ASSISTANT GEN" not in text
    assert prompt_tokens == len(tokenizer(text, add_special_tokens=False)["input_ids"])
    # "ASSISTANT one two three END" = 5 tokens (the model's EOS is not appended: the template ends the turn itself)
    assert completion_tokens[1] == completion_tokens[0] - 2 and completion_tokens[0] >= 5


def test_completion_is_not_rendered_alone(halo_dir):
    """Rendered alone a completion would gain an empty system turn; the full-minus-prompt split does not."""
    measure = bg.halo_measurer(halo_dir)
    _, (n,) = measure(prompt_with(), ["one"])
    tokenizer = transformers.AutoTokenizer.from_pretrained(halo_dir)
    alone = tokenizer.apply_chat_template([{"role": "assistant", "content": "one"}], tokenize=True)
    alone = alone["input_ids"] if isinstance(alone, dict) or hasattr(alone, "keys") else alone
    assert n < len(alone)


def test_the_measurement_renders_no_tool_declaration(halo_dir):
    """The rows carry no tools column, so the measurer renders with an empty list and the template's tools branch stays
    off; a template that received one would add "TOOLS ... END" and change the count."""
    measure = bg.halo_measurer(halo_dir)
    tokenizer = transformers.AutoTokenizer.from_pretrained(halo_dir)
    prompt_tokens, _ = measure(prompt_with(), ["one"])
    with_tools = tokenizer.apply_chat_template(
        prompt_with(), tools=[{"type": "function", "function": {"name": "lookup"}}], tokenize=True
    )
    with_tools = with_tools["input_ids"] if hasattr(with_tools, "keys") else with_tools
    assert prompt_tokens < len(with_tools)
