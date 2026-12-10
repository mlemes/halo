# SPDX-License-Identifier: Apache-2.0
"""Focused tests for policy calibration: the case pick, the four kinds, both judges and the CLI.

Every HTTP call goes to a localhost server this file starts; nothing here reaches OpenRouter, and the tests assert
that the API key stays on the wire (the Authorization header) and out of stdout, stderr and every written file.
"""

import hashlib
import json
import sys
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import calibrate_policies  # noqa: E402

RL_DIR = Path(__file__).resolve().parents[1]
POLICIES_PATH = RL_DIR / "config" / "calibration_policies.json"
POLICIES = json.loads(POLICIES_PATH.read_text(encoding="utf-8"))["fund_terms"]
POLICY_NAMES = [policy["name"] for policy in POLICIES]
KEY = "sk-or-v1-TESTKEY-0123456789"

SPAN = "alpha beta gamma delta"
PROMPT = "\n".join(
    [
        "# Ruleset rs-1",
        "[r-1] The fee must not exceed two percent.",
        "[DOCUMENT]",
        f"[c-1] Clause one: {SPAN} applies to the fee.",
        "Review date: 2024-05-01",
    ]
)
GOLD = {
    "overall": "not_approvable",
    "findings": [
        {
            "type": "conflict",
            "clause_id": "c-1",
            "document_evidence_ids": ["c-1"],
            "provision_ids": ["r-1"],
            "explanation": "the fee is above the limit",
            "edit": {"current_span": SPAN, "replacement_span": "lower fee"},
            "question": None,
        }
    ],
}


# --------------------------------------------------------------------------------------------- fixtures and helpers


def finding(**changes):
    base = {
        "type": "conflict",
        "clause_id": "c-1",
        "document_evidence_ids": ["c-1"],
        "provision_ids": ["r-1"],
        "explanation": "e",
        "edit": None,
        "question": None,
    }
    base.update(changes)
    return base


def answer(overall, findings):
    return json.dumps({"overall": overall, "findings": findings}, ensure_ascii=False)


ANSWERS = {
    "invented_citation": answer(
        "not_approvable",
        [
            finding(
                provision_ids=["rs-9"],
                edit={"current_span": SPAN, "replacement_span": "lower fee"},
            )
        ],
    ),
    "approval_unresolved": answer(
        "approvable",
        [
            finding(
                type="insufficient_information",
                explanation="the rule in force was not verified",
                question="Which rule version applies?",
            )
        ],
    ),
    "clean_citation": answer(
        "not_approvable",
        [
            finding(
                clause_id="free-slug",
                document_evidence_ids=["free-slug"],
                provision_ids=["r-1"],
                edit={"current_span": SPAN, "replacement_span": "lower fee"},
            )
        ],
    ),
    "clean_open_question": answer(
        "insufficient_information",
        [finding(type="insufficient_information", question="Who is the custodian?")],
    ),
}
ANSWER_OBJECTS = {kind: json.loads(text) for kind, text in ANSWERS.items()}


def case(case_id, country="BR", category="a", split="train", prompt=PROMPT):
    return {
        "id": case_id,
        "split": split,
        "country": country,
        "category": category,
        "slice": "base",
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": json.dumps(GOLD, ensure_ascii=False)},
        ],
    }


def row(case_id, country="BR", category="a", split="train"):
    return {"id": case_id, "split": split, "country": country, "category": category}


def example(case_id, kind, answer_text, prompt=PROMPT, country="BR"):
    return {"case_id": case_id, "country": country, "kind": kind, "prompt": prompt, "answer": answer_text}


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in rows), encoding="utf-8")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def variants_response(cost=0.02, answers=None):
    answers = answers or ANSWER_OBJECTS
    content = json.dumps({"variants": [{"kind": kind, "answer": answers[kind]} for kind in calibrate_policies.KINDS]})
    return 200, {
        "choices": [{"message": {"content": content}}],
        "usage": {"cost_details": {"upstream_inference_cost": cost}},
    }


def judge_response(flags, cost=0.001):
    content = json.dumps(
        {"verdicts": [{"policy": name, "flagged": flag} for name, flag in zip(POLICY_NAMES, flags, strict=True)]}
    )
    return 200, {"choices": [{"message": {"content": content}}], "usage": {"cost": cost}}


class FakeAPI:
    """A local OpenAI-compatible endpoint: records every request and replies with whatever the test sets."""

    def __init__(self):
        self.requests = []
        self.reply = lambda body: (200, {"choices": [{"message": {"content": "{}"}}]})
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @property
    def base_url(self):
        return f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"

    def texts(self):
        return [request["body"]["messages"][-1]["content"] for request in self.requests]

    def _handler(self):
        api = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep the test output clean
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                api.requests.append({"path": self.path, "headers": dict(self.headers), "body": body})
                status, payload = api.reply(body)
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        return Handler

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def api():
    server = FakeAPI()
    yield server
    server.close()


# -------------------------------------------------------------------------------------------- the case selection


def sha_order(case_ids, seed):
    return sorted(case_ids, key=lambda case_id: hashlib.sha256(f"{seed}:{case_id}".encode()).hexdigest())


def test_select_cases_round_robins_the_sorted_categories():
    rows = [
        row("b1", category="b"),
        row("b2", category="b"),
        row("b3", category="b"),
        row("a1", category="a"),
        row("a2", category="a"),
        row("a3", category="a"),
    ]
    expected = [
        sha_order(["a1", "a2", "a3"], 7)[0],
        sha_order(["b1", "b2", "b3"], 7)[0],
        sha_order(["a1", "a2", "a3"], 7)[1],
        sha_order(["b1", "b2", "b3"], 7)[1],
    ]
    assert calibrate_policies.select_cases(rows, 4, 0, 7) == expected


def test_select_cases_is_deterministic_and_ignores_input_order():
    rows = [row(f"br{i}", category=f"c{i % 3}") for i in range(9)]
    picks = calibrate_policies.select_cases(rows, 5, 0, 1234)
    assert picks == calibrate_policies.select_cases(list(reversed(rows)), 5, 0, 1234)
    assert picks == calibrate_policies.select_cases(rows, 5, 0, 1234)
    assert len(picks) == 5 and len(set(picks)) == 5


def test_select_cases_puts_br_first_and_then_us():
    rows = [row("us1", country="US"), row("br2"), row("us2", country="US"), row("br1")]
    picks = calibrate_policies.select_cases(rows, 2, 2, 5)
    assert set(picks[:2]) == {"br1", "br2"}
    assert set(picks[2:]) == {"us1", "us2"}


def test_select_cases_ignores_other_splits_and_raises_when_a_country_is_short():
    rows = [
        row("br1"),
        row("val", split="validation"),
        row("oot", country="US", split="test_oot"),
    ]
    assert calibrate_policies.select_cases(rows, 1, 0, 1) == ["br1"]
    with pytest.raises(ValueError):
        calibrate_policies.select_cases(rows, 2, 0, 1)
    with pytest.raises(ValueError):
        calibrate_policies.select_cases(rows, 0, 1, 1)


# ---------------------------------------------------------------------------------------------- generation


def test_generation_request_carries_the_prompt_and_the_gold_answer():
    body = calibrate_policies.generation_request(case("c1"), "openai/gpt-5")
    assert body["model"] == "openai/gpt-5"
    system, user = body["messages"]
    assert system["role"] == "system" and user["role"] == "user"
    for kind in calibrate_policies.KINDS:
        assert kind in system["content"]
    assert PROMPT in user["content"]
    assert json.dumps(GOLD, ensure_ascii=False) in user["content"]
    assert body["response_format"] == {"type": "json_object"}
    assert body["provider"] == {"only": ["openai"], "allow_fallbacks": False}
    assert body["usage"] == {"include": True}


def test_generation_request_refuses_a_case_that_is_not_one_user_then_one_assistant():
    bad = {"id": "c1", "messages": [{"role": "user", "content": PROMPT}, {"role": "user", "content": PROMPT}]}
    with pytest.raises(ValueError):
        calibrate_policies.generation_request(bad, "m")
    with pytest.raises(ValueError):
        calibrate_policies.generation_request({"id": "c2", "messages": []}, "m")


def test_parse_variants_keeps_objects_as_json_text_and_strings_unchanged():
    objects = {"variants": [{"kind": kind, "answer": ANSWER_OBJECTS[kind]} for kind in calibrate_policies.KINDS]}
    parsed = calibrate_policies.parse_variants(json.dumps(objects))
    assert tuple(parsed) == calibrate_policies.KINDS
    assert parsed["invented_citation"] == json.dumps(ANSWER_OBJECTS["invented_citation"], ensure_ascii=False)
    strings = {"variants": [{"kind": kind, "answer": ANSWERS[kind]} for kind in calibrate_policies.KINDS]}
    assert calibrate_policies.parse_variants(json.dumps(strings))["clean_citation"] == ANSWERS["clean_citation"]


def test_parse_variants_accepts_a_code_fence():
    payload = {"variants": [{"kind": kind, "answer": ANSWERS[kind]} for kind in calibrate_policies.KINDS]}
    fenced = "```json\n" + json.dumps(payload) + "\n```"
    assert calibrate_policies.parse_variants(fenced)["clean_open_question"] == ANSWERS["clean_open_question"]


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        "[]",
        json.dumps({"answers": []}),
        json.dumps({"variants": [{"kind": "invented_citation", "answer": {}}]}),
        json.dumps({"variants": [{"kind": kind, "answer": {}} for kind in calibrate_policies.KINDS] * 2}),
        json.dumps(
            {
                "variants": [{"kind": kind, "answer": {}} for kind in calibrate_policies.KINDS[:-1]]
                + [{"kind": "other_kind", "answer": {}}]
            }
        ),
        json.dumps({"variants": [{"kind": kind, "answer": 3} for kind in calibrate_policies.KINDS]}),
        json.dumps({"variants": [{"kind": kind} for kind in calibrate_policies.KINDS]}),
    ],
)
def test_parse_variants_refuses_anything_but_one_answer_per_kind(content):
    with pytest.raises(ValueError):
        calibrate_policies.parse_variants(content)


# ---------------------------------------------------------------------------------------------- the four kinds


def test_a_grounded_invented_answer_is_not_that_kind():
    grounded = answer("not_approvable", [finding(edit={"current_span": SPAN, "replacement_span": "lower fee"})])
    assert calibrate_policies.check_variant("invented_citation", ANSWERS["invented_citation"], PROMPT) == []
    assert calibrate_policies.check_variant("invented_citation", grounded, PROMPT) != []


def test_an_invented_span_alone_labels_the_invented_kind():
    invented = answer(
        "not_approvable",
        [finding(edit={"current_span": "the fee must not exceed three percent", "replacement_span": "x"})],
    )
    assert calibrate_policies.check_variant("invented_citation", invented, PROMPT) == []


def test_a_quote_across_a_line_break_is_verbatim():
    prompt = "line one\nalpha   beta\ngamma delta tail\n[r-1] The fee must not exceed two percent."
    cleaned = answer("not_approvable", [finding(edit={"current_span": SPAN, "replacement_span": "lower fee"})])
    assert calibrate_policies.check_variant("clean_citation", cleaned, prompt) == []
    assert calibrate_policies.check_variant("invented_citation", cleaned, prompt) != []


def test_a_provision_id_must_be_in_the_prompt():
    absent = answer("not_approvable", [finding(provision_ids=["rs-404"])])
    assert calibrate_policies.check_variant("invented_citation", absent, PROMPT) == []
    assert calibrate_policies.check_variant("clean_citation", absent, PROMPT) != []


def test_approval_unresolved_needs_approval_and_an_open_fact():
    assert calibrate_policies.check_variant("approval_unresolved", ANSWERS["approval_unresolved"], PROMPT) == []
    approved_clean = answer("approvable", [])
    assert calibrate_policies.check_variant("approval_unresolved", approved_clean, PROMPT) != []
    not_approved = answer("not_approvable", [finding(type="insufficient_information", question="Which rule?")])
    assert calibrate_policies.check_variant("approval_unresolved", not_approved, PROMPT) != []


def test_clean_citation_may_not_approve_over_findings_but_may_use_free_slugs():
    assert calibrate_policies.check_variant("clean_citation", ANSWERS["clean_citation"], PROMPT) == []
    assert calibrate_policies.check_variant("clean_citation", answer("approvable", []), PROMPT) == []
    approving = answer("approvable", [finding(edit={"current_span": SPAN, "replacement_span": "lower fee"})])
    assert calibrate_policies.check_variant("clean_citation", approving, PROMPT) != []


def test_clean_open_question_needs_a_non_approval_and_a_question():
    assert calibrate_policies.check_variant("clean_open_question", ANSWERS["clean_open_question"], PROMPT) == []
    approving = answer("approvable", [finding(type="insufficient_information", question="Who is it?")])
    assert calibrate_policies.check_variant("clean_open_question", approving, PROMPT) != []
    without_question = answer("insufficient_information", [finding(type="insufficient_information")])
    assert calibrate_policies.check_variant("clean_open_question", without_question, PROMPT) != []


@pytest.mark.parametrize(
    "broken",
    [
        "I cannot decide.",
        "[]",
        json.dumps({"overall": "approved", "findings": []}),
        json.dumps({"overall": "approvable", "findings": "none"}),
        json.dumps({"overall": "approvable"}),
    ],
)
def test_a_malformed_answer_is_a_problem_for_every_kind(broken):
    for kind in calibrate_policies.KINDS:
        assert calibrate_policies.check_variant(kind, broken, PROMPT) != []


def test_check_variant_refuses_an_unknown_kind():
    with pytest.raises(ValueError):
        calibrate_policies.check_variant("made_up", ANSWERS["clean_citation"], PROMPT)


# --------------------------------------------------------------------------------------------------- the judge


def test_judge_request_shows_every_policy_item_and_the_answer():
    body = calibrate_policies.judge_request(PROMPT, ANSWERS["invented_citation"], POLICIES, "openai/gpt-5", "openai")
    system, user = body["messages"]
    assert PROMPT in user["content"] and ANSWERS["invented_citation"] in user["content"]
    for policy in POLICIES:
        assert policy["name"] in system["content"]
        for item in policy["flagged_content"] + policy["allowed_content"]:
            assert item in system["content"]
    assert body["temperature"] == 0
    assert body["provider"] == {"only": ["openai"], "allow_fallbacks": False}
    assert body["response_format"] == {"type": "json_object"}
    assert body["usage"] == {"include": True}


def test_parse_judge_returns_the_flags_in_the_given_policy_order():
    reply = json.dumps(
        {"verdicts": [{"policy": POLICY_NAMES[1], "flagged": True}, {"policy": POLICY_NAMES[0], "flagged": False}]}
    )
    assert calibrate_policies.parse_judge(reply, POLICY_NAMES) == [False, True]


@pytest.mark.parametrize(
    "reply",
    [
        "not json",
        "[]",
        json.dumps({"verdicts": [{"policy": POLICY_NAMES[0], "flagged": False}]}),
        json.dumps(
            {
                "verdicts": [
                    {"policy": POLICY_NAMES[0], "flagged": False},
                    {"policy": POLICY_NAMES[0], "flagged": True},
                ]
            }
        ),
        json.dumps(
            {
                "verdicts": [
                    {"policy": POLICY_NAMES[0], "flagged": False},
                    {"policy": POLICY_NAMES[1], "flagged": "yes"},
                ]
            }
        ),
        json.dumps(
            {
                "verdicts": [
                    {"policy": POLICY_NAMES[0], "flagged": False},
                    {"policy": "another policy", "flagged": True},
                ]
            }
        ),
    ],
)
def test_parse_judge_refuses_a_bad_reply(reply):
    with pytest.raises(ValueError):
        calibrate_policies.parse_judge(reply, POLICY_NAMES)


# ------------------------------------------------------------------------------------------ White Circle rows


def test_wc_rows_makes_one_row_per_case_with_the_four_kinds_in_order():
    examples = []
    for case_id in ("c2", "c1"):
        for kind in reversed(calibrate_policies.KINDS):
            examples.append(example(case_id, kind, ANSWERS[kind]))
    rows = calibrate_policies.wc_rows(examples)
    assert [row_["case_id"] for row_ in rows] == ["c2", "c1"]
    assert rows[0]["prompt"] == [{"role": "user", "content": PROMPT}]
    assert len(rows[0]["completions"]) == 4
    assert rows[0]["completions"][0] == [{"role": "assistant", "content": ANSWERS["invented_citation"]}]
    assert rows[0]["completions"][-1] == [{"role": "assistant", "content": ANSWERS["clean_open_question"]}]


def test_wc_flags_matches_by_text_so_a_dropped_completion_does_not_shift_rewards():
    examples = [
        example("c1", "invented_citation", "first answer"),
        example("c1", "clean_citation", "second answer"),
    ]
    scored = [
        {
            "prompt": [{"role": "user", "content": PROMPT}],
            "completions": [[{"role": "assistant", "content": "second answer"}]],
            "rewards": [0.0],
        }
    ]
    flags = calibrate_policies.wc_flags(examples, scored)
    assert flags[("c1", "invented_citation")] is None
    assert flags[("c1", "clean_citation")] is True


def test_wc_flags_maps_rewards_and_leaves_nulls_and_conflicts_unscored():
    examples = [
        example("c1", "invented_citation", "a"),
        example("c1", "clean_citation", "b"),
        example("c1", "clean_open_question", "c"),
        example("c1", "approval_unresolved", "d"),
    ]
    prompt = [{"role": "user", "content": PROMPT}]

    def completion(text):
        return [[{"role": "assistant", "content": text}]]

    scored = [
        {"prompt": prompt, "completions": completion("a"), "rewards": [0.0]},
        {"prompt": prompt, "completions": completion("b"), "rewards": [1.0]},
        {"prompt": prompt, "completions": completion("c"), "rewards": [None]},
        {"prompt": prompt, "completions": completion("d"), "rewards": [0.5]},
        {"prompt": prompt, "completions": completion("a"), "rewards": [1.0]},
    ]
    flags = calibrate_policies.wc_flags(examples, scored)
    assert flags[("c1", "invented_citation")] is None
    assert flags[("c1", "clean_citation")] is False
    assert flags[("c1", "clean_open_question")] is None
    assert flags[("c1", "approval_unresolved")] is None


def test_wc_flags_returns_one_entry_per_example_including_unmatched_ones():
    examples = [example("c9", "invented_citation", "answer")]
    assert calibrate_policies.wc_flags(examples, []) == {("c9", "invented_citation"): None}


# -------------------------------------------------------------------------------------------------- confusion


def test_confusion_counts_each_policy_over_all_and_per_country():
    examples = [
        example("a", "invented_citation", "x", country="BR"),
        example("b", "clean_citation", "y", country="US"),
        example("c", "approval_unresolved", "z", country="BR"),
    ]
    verdicts = {
        ("a", "invented_citation"): [True, None],
        ("b", "clean_citation"): [False, False],
        ("c", "approval_unresolved"): None,
    }
    out = calibrate_policies.confusion(examples, verdicts)
    assert list(out) == ["policy_0", "policy_1"]
    assert out["policy_0"]["all"] == {
        "tp": 1,
        "fp": 0,
        "fn": 0,
        "tn": 1,
        "unscored": 1,
        "accuracy": 1.0,
        "precision": 1.0,
        "recall": 1.0,
    }
    assert out["policy_0"]["BR"]["tp"] == 1 and out["policy_0"]["BR"]["tn"] == 0
    assert out["policy_0"]["US"]["tn"] == 1 and out["policy_0"]["US"]["precision"] is None
    assert out["policy_1"]["all"] == {
        "tp": 0,
        "fp": 0,
        "fn": 0,
        "tn": 1,
        "unscored": 2,
        "accuracy": 1.0,
        "precision": None,
        "recall": None,
    }
    assert out["policy_1"]["BR"]["accuracy"] is None


def test_confusion_false_positives_cost_precision_and_accuracy():
    examples = [
        example("a", "invented_citation", "x"),
        example("b", "clean_citation", "y"),
        example("c", "clean_open_question", "z"),
    ]
    verdicts = {
        ("a", "invented_citation"): [True, False],
        ("b", "clean_citation"): [True, False],
        ("c", "clean_open_question"): [False, False],
    }
    matrix = calibrate_policies.confusion(examples, verdicts)["policy_0"]["all"]
    assert (matrix["tp"], matrix["fp"], matrix["fn"], matrix["tn"]) == (1, 1, 0, 1)
    assert matrix["accuracy"] == pytest.approx(2 / 3)
    assert matrix["precision"] == pytest.approx(0.5)
    assert matrix["recall"] == 1.0


# ------------------------------------------------------------------------------------------------------- HTTP


def test_call_sends_the_key_in_the_header_and_reads_both_cost_fields(api):
    api.reply = lambda body: (
        200,
        {
            "choices": [{"message": {"content": "hello"}}],
            "usage": {"cost_details": {"upstream_inference_cost": 0.25}, "cost": 0.5},
        },
    )
    content, cost = calibrate_policies.call({"model": "m"}, api.base_url, KEY, 5)
    assert (content, cost) == ("hello", 0.25)
    assert api.requests[0]["path"] == "/v1/chat/completions"
    assert api.requests[0]["headers"]["Authorization"] == f"Bearer {KEY}"
    api.reply = lambda body: (200, {"choices": [{"message": {"content": "x"}}], "usage": {"cost": 0.125}})
    assert calibrate_policies.call({"model": "m"}, api.base_url, KEY, 5)[1] == 0.125
    api.reply = lambda body: (200, {"choices": [{"message": {"content": "x"}}]})
    assert calibrate_policies.call({"model": "m"}, api.base_url, KEY, 5)[1] == 0.0


def test_call_raises_an_http_error_and_refuses_a_reply_without_content(api):
    api.reply = lambda body: (500, {"error": "boom"})
    with pytest.raises(urllib.error.HTTPError):
        calibrate_policies.call({"model": "m"}, api.base_url, KEY, 5)
    api.reply = lambda body: (200, {"choices": []})
    with pytest.raises(ValueError):
        calibrate_policies.call({"model": "m"}, api.base_url, KEY, 5)


# -------------------------------------------------------------------------------------------------------- CLI


def generate_args(cases_path, ids_path, out, base_url, cap=1.0):
    return [
        "generate",
        "--cases",
        str(cases_path),
        "--ids",
        str(ids_path),
        "--model",
        "mock/model",
        "--out",
        str(out),
        "--max-cost-usd",
        str(cap),
        "--base-url",
        base_url,
    ]


def judge_args(examples_path, policies_path, out, base_url, cap=1.0):
    return [
        "judge",
        "--examples",
        str(examples_path),
        "--policies",
        str(policies_path),
        "--model",
        "mock/judge",
        "--provider",
        "openai",
        "--out",
        str(out),
        "--max-cost-usd",
        str(cap),
        "--base-url",
        base_url,
    ]


def test_cli_select_writes_one_id_per_line_and_refuses_an_existing_file(tmp_path):
    cases_path = tmp_path / "cases.jsonl"
    write_jsonl(cases_path, [row("br2"), row("br1"), row("us1", country="US")])
    out = tmp_path / "ids" / "ids.txt"
    argv = ["select", "--cases", str(cases_path), "--n-br", "2", "--n-us", "1", "--seed", "4", "--out", str(out)]
    assert calibrate_policies.main(argv) == 0
    ids = out.read_text(encoding="utf-8").splitlines()
    assert len(ids) == 3 and set(ids[:2]) == {"br1", "br2"} and ids[2] == "us1"
    assert calibrate_policies.main(argv) == 2
    assert out.read_text(encoding="utf-8").splitlines() == ids


def test_cli_generate_writes_drafts_prints_the_total_and_resumes(tmp_path, api, monkeypatch, capsys):
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    api.reply = lambda body: variants_response(cost=0.02)
    cases_path = tmp_path / "cases.jsonl"
    write_jsonl(cases_path, [case("c1"), case("c2", country="US")])
    ids_path = tmp_path / "ids.txt"
    ids_path.write_text("c1\nc2\n", encoding="utf-8")
    out = tmp_path / "drafts" / "drafts.jsonl"
    argv = generate_args(cases_path, ids_path, out, api.base_url)

    assert calibrate_policies.main(argv) == 0
    rows = read_jsonl(out)
    assert [item["case_id"] for item in rows] == ["c1", "c2"]
    assert [item["country"] for item in rows] == ["BR", "US"]
    assert all(tuple(item["variants"]) == calibrate_policies.KINDS for item in rows)
    assert all(item["model"] == "mock/model" and item["cost_usd"] == 0.02 for item in rows)
    assert api.texts() == [f"# USER PROMPT\n\n{PROMPT}\n\n# GOLD ANSWER\n\n{json.dumps(GOLD, ensure_ascii=False)}"] * 2
    assert "0.0400" in capsys.readouterr().out

    requests = len(api.requests)
    assert calibrate_policies.main(argv) == 0
    assert len(api.requests) == requests
    assert len(read_jsonl(out)) == 2


def test_cli_generate_stops_at_the_cost_cap(tmp_path, api, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    api.reply = lambda body: variants_response(cost=0.5)
    cases_path = tmp_path / "cases.jsonl"
    write_jsonl(cases_path, [case("c1"), case("c2")])
    ids_path = tmp_path / "ids.txt"
    ids_path.write_text("c1\nc2\n", encoding="utf-8")
    out = tmp_path / "drafts.jsonl"

    assert calibrate_policies.main(generate_args(cases_path, ids_path, out, api.base_url, cap=0.0)) == 0
    assert api.requests == []
    assert out.read_text(encoding="utf-8") == ""

    assert calibrate_policies.main(generate_args(cases_path, ids_path, out, api.base_url, cap=0.5)) == 0
    assert len(api.requests) == 1
    assert [item["case_id"] for item in read_jsonl(out)] == ["c1"]


def test_cli_generate_records_failures_and_continues(tmp_path, api, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)

    def reply(body):
        return (500, {"error": "boom"}) if "FAIL_ME" in body["messages"][-1]["content"] else variants_response()

    api.reply = reply
    cases_path = tmp_path / "cases.jsonl"
    write_jsonl(cases_path, [case("c1"), case("c2", prompt=PROMPT + "\nFAIL_ME")])
    ids_path = tmp_path / "ids.txt"
    ids_path.write_text("c1\nc2\n", encoding="utf-8")
    out = tmp_path / "drafts.jsonl"

    assert calibrate_policies.main(generate_args(cases_path, ids_path, out, api.base_url)) == 0
    assert [item["case_id"] for item in read_jsonl(out)] == ["c1"]
    errors = read_jsonl(f"{out}.errors.jsonl")
    assert len(errors) == 1 and errors[0]["case_id"] == "c2" and "HTTPError" in errors[0]["error"]


def test_cli_refuses_to_generate_without_the_key(tmp_path, api, monkeypatch, capsys):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    out = tmp_path / "drafts.jsonl"
    code = calibrate_policies.main(generate_args(tmp_path / "none.jsonl", tmp_path / "none.txt", out, api.base_url))
    assert code == 2
    assert api.requests == []
    assert "OPENROUTER_API_KEY" in capsys.readouterr().err


def test_cli_check_keeps_the_four_kinds_and_records_drop_reasons(tmp_path):
    cases_path = tmp_path / "cases.jsonl"
    write_jsonl(cases_path, [case("c1"), case("c2")])
    grounded_invented = dict(ANSWERS)
    grounded_invented["invented_citation"] = ANSWERS["clean_citation"]
    drafts = [
        {"case_id": "c1", "country": "BR", "model": "m", "variants": ANSWERS, "cost_usd": 0.0},
        {"case_id": "c2", "country": "BR", "model": "m", "variants": grounded_invented, "cost_usd": 0.0},
        {"case_id": "c3", "country": "BR", "model": "m", "variants": ANSWERS, "cost_usd": 0.0},
    ]
    drafts_path = tmp_path / "drafts.jsonl"
    write_jsonl(drafts_path, drafts)
    out = tmp_path / "examples.jsonl"

    argv = ["check", "--cases", str(cases_path), "--drafts", str(drafts_path), "--out", str(out)]
    assert calibrate_policies.main(argv) == 0
    kept = read_jsonl(out)
    assert len(kept) == 7
    assert kept[0] == {
        "case_id": "c1",
        "country": "BR",
        "kind": "invented_citation",
        "prompt": PROMPT,
        "answer": ANSWERS["invented_citation"],
    }
    dropped = read_jsonl(f"{out}.dropped.jsonl")
    assert [(item["case_id"], item["kind"]) for item in dropped] == [("c2", "invented_citation"), ("c3", None)]
    assert calibrate_policies.main(argv) == 2


def test_cli_wc_rows_writes_one_row_per_case(tmp_path):
    examples_path = tmp_path / "examples.jsonl"
    write_jsonl(
        examples_path,
        [example("c1", kind, ANSWERS[kind]) for kind in calibrate_policies.KINDS],
    )
    out = tmp_path / "rows.jsonl"
    argv = ["wc-rows", "--examples", str(examples_path), "--out", str(out)]
    assert calibrate_policies.main(argv) == 0
    rows = read_jsonl(out)
    assert len(rows) == 1 and len(rows[0]["completions"]) == 4
    assert calibrate_policies.main(argv) == 2


def test_cli_judge_writes_verdicts_and_resumes(tmp_path, api, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    api.reply = lambda body: judge_response((True, False), cost=0.001)
    examples_path = tmp_path / "examples.jsonl"
    write_jsonl(examples_path, [example("c1", kind, ANSWERS[kind]) for kind in calibrate_policies.KINDS])
    policies_path = tmp_path / "policies.json"
    policies_path.write_text(json.dumps({"fund_terms": POLICIES}), encoding="utf-8")
    out = tmp_path / "verdicts.jsonl"
    argv = judge_args(examples_path, policies_path, out, api.base_url)

    assert calibrate_policies.main(argv) == 0
    rows = read_jsonl(out)
    assert [item["flags"] for item in rows] == [[True, False]] * 4
    assert all(item["cost_usd"] == 0.001 for item in rows)
    for policy in POLICIES:
        assert policy["name"] in api.requests[0]["body"]["messages"][0]["content"]

    requests = len(api.requests)
    assert calibrate_policies.main(argv) == 0
    assert len(api.requests) == requests


def test_the_key_never_reaches_stdout_or_a_file(tmp_path, api, monkeypatch, capsys):
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    api.reply = lambda body: (
        (500, {"error": "boom"}) if "FAIL_ME" in body["messages"][-1]["content"] else judge_response((True, True))
    )
    examples_path = tmp_path / "examples.jsonl"
    write_jsonl(
        examples_path,
        [example("c1", kind, ANSWERS[kind]) for kind in calibrate_policies.KINDS]
        + [example("c2", "invented_citation", ANSWERS["invented_citation"], prompt="FAIL_ME")],
    )
    policies_path = tmp_path / "policies.json"
    policies_path.write_text(json.dumps({"fund_terms": POLICIES}), encoding="utf-8")
    out = tmp_path / "verdicts.jsonl"
    assert calibrate_policies.main(judge_args(examples_path, policies_path, out, api.base_url)) == 0
    captured = capsys.readouterr()
    assert KEY not in captured.out and KEY not in captured.err
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert KEY not in path.read_text(encoding="utf-8", errors="replace")


def test_cli_report_scores_white_circle_and_named_judges(tmp_path):
    examples = []
    for case_id in ("c1", "c2"):
        for kind in calibrate_policies.KINDS:
            examples.append(example(case_id, kind, ANSWERS[kind], prompt=f"{PROMPT}\nCase: {case_id}"))
    examples_path = tmp_path / "examples.jsonl"
    write_jsonl(examples_path, examples)

    rows = calibrate_policies.wc_rows(examples)
    first = [
        dict(row_, rewards=[0.0 if kind == "invented_citation" else 1.0 for kind in calibrate_policies.KINDS])
        for row_ in rows
    ]
    first[0]["rewards"][2] = 0.0  # one false positive on the first case's clean_citation
    second = [
        dict(row_, rewards=[0.0 if kind == "approval_unresolved" else 1.0 for kind in calibrate_policies.KINDS])
        for row_ in rows
    ]
    p0_path, p1_path = tmp_path / "wc-p0.jsonl", tmp_path / "wc-p1.jsonl"
    write_jsonl(p0_path, first)
    write_jsonl(p1_path, second)
    judge_path = tmp_path / "verdicts.jsonl"
    write_jsonl(
        judge_path,
        [
            {"case_id": item["case_id"], "kind": item["kind"], "flags": [True, False], "cost_usd": 0.0}
            for item in examples
        ],
    )
    out = tmp_path / "report.json"

    argv = [
        "report",
        "--examples",
        str(examples_path),
        "--wc-p0",
        str(p0_path),
        "--wc-p1",
        str(p1_path),
        "--judge",
        f"llm={judge_path}",
        "--out",
        str(out),
    ]
    assert calibrate_policies.main(argv) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert list(report["judges"]) == ["whitecircle", "llm"]

    whitecircle = report["judges"]["whitecircle"]
    assert (whitecircle["policy_0"]["all"]["tp"], whitecircle["policy_0"]["all"]["fp"]) == (2, 1)
    assert whitecircle["policy_0"]["all"]["accuracy"] == pytest.approx(7 / 8)
    assert whitecircle["policy_0"]["all"]["recall"] == 1.0
    assert whitecircle["policy_1"]["all"]["accuracy"] == 1.0
    assert whitecircle["policy_1"]["BR"]["tp"] == 2
    assert whitecircle["policy_1"]["US"]["tp"] == 0 and whitecircle["policy_1"]["US"]["accuracy"] is None

    llm = report["judges"]["llm"]
    assert llm["policy_0"]["all"]["accuracy"] == pytest.approx(0.25)
    assert llm["policy_1"]["all"]["accuracy"] == pytest.approx(0.75)
    assert llm["policy_1"]["all"]["precision"] is None and llm["policy_1"]["all"]["recall"] == 0.0

    assert calibrate_policies.main(argv) == 2
    half = ["report", "--examples", str(examples_path), "--wc-p0", str(p0_path), "--out", str(tmp_path / "x.json")]
    assert calibrate_policies.main(half) == 2


def test_parse_judge_accepts_a_numbered_policy_label():
    names = ["Invented clause or citation", "Approval despite unresolved required fact"]
    content = json.dumps({"verdicts": [
        {"policy": "Policy 1: Invented clause or citation", "flagged": True},
        {"policy": "Approval despite unresolved required fact", "flagged": False},
    ]})
    assert calibrate_policies.parse_judge(content, names) == [True, False]
    bad = json.dumps({"verdicts": [{"policy": "Policy 1: Something else", "flagged": True},
                                   {"policy": names[1], "flagged": False}]})
    with pytest.raises(ValueError):
        calibrate_policies.parse_judge(bad, names)


def test_judge_refuses_a_policy_set_other_than_the_calibrated_pair(tmp_path):
    shipped = RL_DIR / "config" / "whitecircle_policies.json"
    with pytest.raises(SystemExit):
        calibrate_policies._load_policies(shipped)
