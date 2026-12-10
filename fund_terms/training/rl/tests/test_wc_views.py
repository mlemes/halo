# SPDX-License-Identifier: Apache-2.0
"""Focused tests for the per-policy White Circle input views and the per-policy combination."""

import pytest

import wc_cache
import wc_views


def br_prompt():
    return (
        "Analyse the document against the rules.\n"
        "[CONTEXTO REGULATÓRIO]\n"
        "[redação aplicável à data | versão: v1]\n"
        "\n"
        "[r-1] Rule one: the fee must not exceed two percent.\n"
        "\n"
        "[r-2] Rule two: the manager must disclose the custodian.\n"
        "\n"
        "[DOCUMENTO]\n"
        "[c-1] Clause one: the fee is three percent.\n"
    )


def us_prompt():
    return (
        "Analyse the document against the rules.\n"
        "[REGULATORY CONTEXT]\n"
        "[wording applicable at the review date | version: v1]\n"
        "\n"
        "[sec-23c-3-a-3] Rule three.\n"
        "\n"
        "[DOCUMENT]\n"
        "[c-1] Clause one.\n"
    )


def user_prompt(text):
    return [{"role": "user", "content": text}]


# ------------------------------------------------------------------ split_text


def test_split_text_respects_the_byte_limit_with_multibyte_characters():
    text = "a" + "é" * 20 + "😀" * 5
    pieces = wc_views.split_text(text, limit=5)
    assert "".join(pieces) == text
    assert all(piece and len(piece.encode("utf-8")) <= 5 for piece in pieces)
    # every piece decodes as UTF-8: no multi-byte character was cut in half
    assert "".join(piece.encode("utf-8").decode("utf-8") for piece in pieces) == text


def test_split_text_cuts_right_after_a_newline_when_one_fits():
    pieces = wc_views.split_text("abc\ndef\nghi", limit=4)
    assert pieces == ["abc\n", "def\n", "ghi"]
    assert "".join(pieces) == "abc\ndef\nghi"


def test_split_text_cuts_an_overlong_line_at_a_character_boundary():
    text = "é" * 11
    pieces = wc_views.split_text(text, limit=5)
    assert "".join(pieces) == text
    assert all(len(piece.encode("utf-8")) <= 5 for piece in pieces)
    assert pieces == ["éé", "éé", "éé", "éé", "éé", "é"]


def test_split_text_fitting_text_and_empty_text_and_small_limit():
    assert wc_views.split_text("a\nb") == ["a\nb"]
    assert wc_views.split_text("") == [""]
    with pytest.raises(ValueError):
        wc_views.split_text("abc", limit=3)


# --------------------------------------------------------------- provision_ids


def test_provision_ids_reads_only_lines_that_start_with_an_id():
    context = "[r-1] one\n[ X ] marker\n[redação aplicável | versão: v1]\n[UPPER]\n[r-1] repeat\n[r.2] two\n"
    assert wc_views.provision_ids(context) == ["r-1", "r.2"]


# ---------------------------------------------------------------- compact_text


def test_compact_text_leaves_no_rule_text_and_keeps_the_document_verbatim():
    text = br_prompt()
    document = text[text.index("[DOCUMENTO]") :]
    compact = wc_views.compact_text(text)
    assert compact.startswith("Analyse the document against the rules.\n")
    assert wc_views._BR_HEADER in compact
    assert compact.count("[r-1]") == 1 and compact.count("[r-2]") == 1
    assert "Rule one" not in compact and "Rule two" not in compact
    assert compact.endswith(document)
    assert "[c-1] Clause one: the fee is three percent." in compact


def test_compact_text_uses_the_english_header_for_the_us_markers():
    compact = wc_views.compact_text(us_prompt())
    assert wc_views._US_HEADER in compact
    assert wc_views._BR_HEADER not in compact
    assert "[sec-23c-3-a-3]" in compact
    assert "Rule three." not in compact


@pytest.mark.parametrize(
    "text",
    [
        "no markers at all",
        "Instructions.\n[CONTEXTO REGULATÓRIO]\n[r-1] rule\n",  # no document marker
        "Instructions.\n[DOCUMENTO]\n[c-1] clause\n",  # no context marker
        "Instructions.\n[DOCUMENTO]\n[c-1] clause\n\n[CONTEXTO REGULATÓRIO]\n[r-1] rule\n",
        "Instructions.\n[REGULATORY CONTEXT]\n[r-1] rule\n",  # no U.S. document marker
    ],
)
def test_compact_text_refuses_missing_markers_or_the_wrong_order(text):
    with pytest.raises(ValueError):
        wc_views.compact_text(text)


# ------------------------------------------------------------------ view_prompt


def test_view_prompt_compact_is_the_compact_text_split_into_messages():
    prompt = user_prompt(br_prompt())
    before = [dict(message) for message in prompt]
    messages = wc_views.view_prompt(prompt, "compact")
    assert messages and all(message["role"] == "user" for message in messages)
    assert "".join(message["content"] for message in messages) == wc_views.compact_text(br_prompt())
    assert prompt == before  # never mutated


def test_view_prompt_answer_only_is_the_stub():
    messages = wc_views.view_prompt(user_prompt(br_prompt()), "answer_only")
    assert messages == [{"role": "user", "content": wc_views.ANSWER_ONLY_STUB}]
    assert len(wc_views.ANSWER_ONLY_STUB.encode("utf-8")) < 300
    assert "omitted" in wc_views.ANSWER_ONLY_STUB


@pytest.mark.parametrize(
    "prompt, view",
    [
        (user_prompt(br_prompt()), "unknown"),
        ([], "compact"),
        ([{"role": "system", "content": "x"}], "compact"),
        ([{"role": "user", "content": "x"}, {"role": "user", "content": "y"}], "compact"),
        ([{"role": "user", "content": 1}], "compact"),
        ("not a list", "compact"),
    ],
)
def test_view_prompt_refuses_an_unknown_view_or_a_bad_prompt(prompt, view):
    with pytest.raises(ValueError):
        wc_views.view_prompt(prompt, view)


# -------------------------------------------------------------------- view_rows


def test_view_rows_keeps_order_and_original_completions():
    completions_a = [[{"role": "assistant", "content": "a"}]]
    completions_b = [[{"role": "assistant", "content": "b"}]]
    rows = [
        {"case_id": "a", "prompt": user_prompt(br_prompt()), "completions": completions_a, "extra": 1},
        {"case_id": "b", "prompt": user_prompt(us_prompt()), "completions": completions_b},
    ]
    viewed = wc_views.view_rows(rows, "answer_only")
    assert [row["row_index"] for row in viewed] == [0, 1]
    assert [row["case_id"] for row in viewed] == ["a", "b"]
    assert [row["completions"] for row in viewed] == [completions_a, completions_b]
    assert [row["prompt"] for row in viewed] == [
        [{"role": "user", "content": wc_views.ANSWER_ONLY_STUB}],
        [{"role": "user", "content": wc_views.ANSWER_ONLY_STUB}],
    ]
    assert "extra" not in viewed[0]


# ---------------------------------------------------------------------- combine


def assembled(index, rewards, completions):
    return {
        "case_id": f"c{index}",
        "row_index": index,
        "prompt": user_prompt("view prompt"),
        "completions": completions,
        "rewards": rewards,
    }


def original_rows():
    return [
        {"case_id": "c0", "prompt": user_prompt("original 0"), "completions": ["a", "b"]},
        {"case_id": "c1", "prompt": user_prompt("original 1"), "completions": ["c", "d"]},
    ]


def test_combine_averages_the_policies_and_keeps_each_policies_rewards():
    rows = original_rows()
    per_policy = {
        "invented": [
            assembled(0, [1.0, 0.0], rows[0]["completions"]),
            assembled(1, [0.5, 1.0], rows[1]["completions"]),
        ],
        "unresolved": [
            assembled(0, [0.0, 1.0], rows[0]["completions"]),
            assembled(1, [0.5, 0.0], rows[1]["completions"]),
        ],
    }
    combined = wc_cache.combine(rows, per_policy)
    assert [row["case_id"] for row in combined] == ["c0", "c1"]
    assert [row["rewards"] for row in combined] == [[0.5, 0.5], [0.5, 0.5]]
    assert [row["wc_invented"] for row in combined] == [[1.0, 0.0], [0.5, 1.0]]
    assert [row["wc_unresolved"] for row in combined] == [[0.0, 1.0], [0.5, 0.0]]
    assert combined[0]["prompt"] == rows[0]["prompt"] and combined[0]["completions"] == rows[0]["completions"]
    assert set(combined[0]) == {"case_id", "prompt", "completions", "rewards", "wc_invented", "wc_unresolved"}


def test_combine_leaves_out_a_row_absent_from_one_policy():
    rows = original_rows()
    per_policy = {
        "invented": [assembled(0, [1.0, 0.0], rows[0]["completions"])],
        "unresolved": [
            assembled(0, [0.0, 1.0], rows[0]["completions"]),
            assembled(1, [1.0, 1.0], rows[1]["completions"]),
        ],
    }
    assert [row["case_id"] for row in wc_cache.combine(rows, per_policy)] == ["c0"]


def test_combine_leaves_out_a_misaligned_policy_row():
    rows = original_rows()
    per_policy = {
        "invented": [assembled(0, [1.0, 0.0], rows[0]["completions"])],
        "unresolved": [assembled(0, [0.0], rows[0]["completions"])],
    }
    assert wc_cache.combine(rows, per_policy) == []


def test_combine_refuses_an_empty_policy_map():
    with pytest.raises(ValueError):
        wc_cache.combine(original_rows(), {})


# ------------------------------------------------------- check_policy_configs


def policy_config(policy, environment="env_8f3a"):
    return f"rewards:\n  - source: whitecircle\n    environment_id: {environment}\n    policies: [{policy}]\n"


def test_check_policy_configs_accepts_one_policy_per_file():
    wc_cache.check_policy_configs([policy_config("p1"), policy_config("p2")], 2, active_policies=2)


def test_check_policy_configs_refuses_a_placeholder():
    with pytest.raises(SystemExit):
        wc_cache.check_policy_configs([policy_config("POLICY_ID_X"), policy_config("p2")], 2, active_policies=2)


def test_check_policy_configs_refuses_more_than_one_policy_per_file():
    with pytest.raises(SystemExit, match="exactly one policy"):
        wc_cache.check_policy_configs([policy_config("p1, p2")], 2, active_policies=2)


def test_check_policy_configs_refuses_repeated_ids():
    with pytest.raises(SystemExit, match="repeat"):
        wc_cache.check_policy_configs([policy_config("p1"), policy_config("p1")], 2, active_policies=2)


def test_check_policy_configs_refuses_a_wrong_total():
    with pytest.raises(SystemExit, match="list 2 policies, expected 3"):
        wc_cache.check_policy_configs([policy_config("p1"), policy_config("p2")], 3, active_policies=3)


def test_check_policy_configs_refuses_an_unconfirmed_active_count():
    with pytest.raises(SystemExit, match="confirmed active"):
        wc_cache.check_policy_configs([policy_config("p1"), policy_config("p2")], 2, active_policies=1)


def test_compact_text_ignores_inline_marker_mentions():
    text = (
        "Instructions mention [DOCUMENTO] and [CONTEXTO REGULATÓRIO] inline.\n"
        "[CONTEXTO REGULATÓRIO]\n[r-1] rule text\n[DOCUMENTO]\nclause\n"
    )
    compacted = wc_views.compact_text(text)
    assert compacted.startswith("Instructions mention [DOCUMENTO] and [CONTEXTO REGULATÓRIO] inline.\n")
    assert "[r-1]\n" in compacted and "rule text" not in compacted
    assert compacted.endswith("[DOCUMENTO]\nclause\n")
