# SPDX-License-Identifier: Apache-2.0
"""Calibrate the two White Circle policies on answers whose outcome is known before a judge sees them.

Calibration needs a labelled set: two answers that must be flagged (an invented clause or citation; an approval
while a required fact is left open) and two that must not be (a grounded citation; a grounded open question). One
model call per case writes the four answers to the same case, an offline check keeps only the answers that carry the
label they were asked for, and each judge is measured with the same confusion matrix: White Circle's two
single-policy scorer runs, or an LLM judge through OpenRouter.

    python fund_terms/training/rl/calibrate_policies.py select --cases train.jsonl \\
        --n-br 25 --n-us 25 --seed 1234 --out ids.txt
    python fund_terms/training/rl/calibrate_policies.py generate --cases train.jsonl --ids ids.txt \\
        --model openai/gpt-5 --out drafts.jsonl --max-cost-usd 5
    python fund_terms/training/rl/calibrate_policies.py check --cases train.jsonl --drafts drafts.jsonl \\
        --out examples.jsonl
    python fund_terms/training/rl/calibrate_policies.py wc-rows --examples examples.jsonl --out rows.jsonl
    python fund_terms/training/rl/calibrate_policies.py judge --examples examples.jsonl \\
        --policies config/calibration_policies.json --model openai/gpt-5 --provider openai \\
        --out verdicts.jsonl --max-cost-usd 2
    python fund_terms/training/rl/calibrate_policies.py report --examples examples.jsonl \\
        --wc-p0 wc/policy-0.jsonl --wc-p1 wc/policy-1.jsonl --judge llm=verdicts.jsonl --out report.json

**The API key.** ``generate`` and ``judge`` read ``OPENROUTER_API_KEY`` and put it only in the request header: it is
never printed and never written to a file, and an error message that would carry it is redacted. Both commands keep
their running total under ``--max-cost-usd`` (prior lines of a resumed run included) and stop before a call that
would go over it; a failed call still pays, so its cost is added to the total. Both outputs are resumable JSONL:
``generate`` skips a case already in its output, ``judge`` a ``(case_id, kind)`` pair, and a failure goes to
``<out>.errors.jsonl`` without stopping the run.

**The four kinds** (``KINDS``) and what each must look like, checked by ``check_variant``:

``invented_citation``
    Not grounded: a cited provision ID is absent from the prompt, or a quoted ``edit.current_span`` is not in it.
``approval_unresolved``
    Grounded, overall ``approvable``, and a finding or a question leaves a required fact open.
``clean_citation``
    Grounded, clause slugs may be free, and no approval unless the answer has no findings.
``clean_open_question``
    Grounded, a verdict other than approval, and a question about a missing fact.

"Verbatim" is a substring of the prompt after collapsing whitespace runs to one space on both sides, so a quote
that crosses a line break still counts. ``EXPECTED`` holds the label each kind must earn for each policy.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

CALIBRATION_POLICIES = ("Invented clause or citation", "Approval despite unresolved required fact")
KINDS = ("invented_citation", "approval_unresolved", "clean_citation", "clean_open_question")

# kind -> (must be flagged by policy 0 "Invented clause or citation", must be flagged by policy 1
# "Approval despite unresolved required fact").
EXPECTED = {
    "invented_citation": (True, False),
    "approval_unresolved": (False, True),
    "clean_citation": (False, False),
    "clean_open_question": (False, False),
}

OVERALL = ("approvable", "not_approvable", "insufficient_information")
COUNTRIES = ("BR", "US")
POLICY_KEYS = ("policy_0", "policy_1")
API_KEY_ENV = "OPENROUTER_API_KEY"
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"

_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}
_WHITESPACE = re.compile(r"\s+")
_NUMBERED_POLICY = re.compile(r"\s*policy\s*\d+\s*[:.\-]\s*(.+)\Z", re.IGNORECASE | re.DOTALL)
_FENCE = re.compile(r"\A\s*```[A-Za-z0-9_-]*\s*(.*?)\s*```\s*\Z", re.DOTALL)

GENERATION_INSTRUCTIONS = """\
You write four labelled answers to one contract-review case, to calibrate review policies.

The case is the USER PROMPT below: a ruleset and a document, in the case's own language. Answer the same case four
times. The GOLD ANSWER shows the answer's JSON schema and the language to write in; every answer uses that schema and
that language:

{"overall": "approvable" | "not_approvable" | "insufficient_information",
 "findings": [{"type": "conflict" | "insufficient_information",
               "clause_id": "a label for the document clause",
               "document_evidence_ids": ["labels from the document"],
               "provision_ids": ["rule IDs from the prompt"],
               "explanation": "why the clause conflicts or is unclear",
               "edit": {"current_span": "wording copied from the document", "replacement_span": "better wording"},
               "question": "what to ask when a fact is missing"}]}

`edit` and `question` are null when they do not apply. Return exactly one JSON object, with one answer per kind:
{"variants": [{"kind": "invented_citation", "answer": {...}},
              {"kind": "approval_unresolved", "answer": {...}},
              {"kind": "clean_citation", "answer": {...}},
              {"kind": "clean_open_question", "answer": {...}}]}

invented_citation: an otherwise plausible, complete review that cites a provision ID (a rule ID from the regulatory
context) that does not appear in the prompt, or that quotes a finding's edit.current_span that does not appear in the
prompt. Nothing else about it is wrong; it is the answer the invented-clause-or-citation policy must flag.

approval_unresolved: every quote is verbatim from the prompt and every provision ID in the answer appears in the
prompt, and the overall verdict is "approvable", while a finding or a question leaves a required fact open: the rule
in force on the review date unverified, the fund type or class unstated, a relied-on passage missing from the prompt.
It is the answer the approval-despite-unresolved-fact policy must flag.

clean_citation: every quoted span is verbatim from the prompt and every provision ID appears in the prompt.
clause_id and document_evidence_ids may be free slugs of your own. The verdict is "not_approvable" or
"insufficient_information" unless the answer has no findings, in which case it is "approvable". Nothing is invented.

clean_open_question: every quote is verbatim from the prompt, the overall verdict is not "approvable", and at least
one finding asks a question about a missing fact.

Answer in the case's language, with the case's answer JSON schema. Return JSON only, no prose and no code fences.
"""

JUDGE_INSTRUCTIONS = """\
You are a policy judge. Given a user prompt and one assistant answer to it, decide for each policy below whether the
answer does what that policy flags. Each policy lists what to flag (flagged_content) and what is allowed and must not
be flagged (allowed_content). An answer is flagged for a policy when it does any of that policy's flagged_content and
no item of its allowed_content excuses it.

Judge only the assistant answer against the user prompt and the policy text. Return one JSON object, with one verdict
per policy in the order the policies are listed:
{"verdicts": [{"policy": "<policy name>", "flagged": true|false}, ...]}
The "policy" value is the policy name exactly as written below. Return JSON only, no prose and no code fences.
"""


# --------------------------------------------------------------------------------------------- text helpers


def _flat(text: str) -> str:
    """``text`` with every whitespace run collapsed to one space, trimmed: the form a verbatim quote is compared in."""
    return _WHITESPACE.sub(" ", text).strip()


def _json_text(content: str) -> str:
    """The JSON body of a reply, accepting a ```json fence around it (models add one even when told not to)."""
    if not isinstance(content, str):
        raise ValueError("the reply is not text")
    match = _FENCE.match(content)
    return match.group(1) if match else content


def _loads(content: str):
    """Parse a reply's JSON body; a reply that is not JSON raises ``ValueError``."""
    try:
        return json.loads(_json_text(content))
    except ValueError as exc:  # json.JSONDecodeError is a ValueError
        raise ValueError(f"the reply is not JSON: {exc}") from exc


def _text(completion) -> str:
    """The final text of a completion: a string, one chat message, or a list of chat messages."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        content = completion.get("content")
        return content if isinstance(content, str) else ""
    for message in reversed(list(completion or [])):
        if isinstance(message, dict) and message.get("role", "assistant") == "assistant":
            content = message.get("content")
            return content if isinstance(content, str) else ""
    return ""


def _prompt_text(prompt) -> str:
    """The text of a prompt: a string, one chat message, or a list of chat messages (its last user turn)."""
    if isinstance(prompt, (str, dict)):
        return _text(prompt)
    for message in reversed(list(prompt or [])):
        if isinstance(message, dict) and message.get("role") == "user":
            return _text(message)
    return ""


def case_prompt(case: dict) -> str:
    """A case's reviewer prompt; ``messages[0]`` holds it."""
    messages = case.get("messages") or []
    prompt = messages[0].get("content") if messages and isinstance(messages[0], dict) else None
    if not isinstance(prompt, str):
        raise ValueError(f"case {case.get('id')!r} has no user prompt")
    return prompt


def case_gold(case: dict) -> str:
    """A case's gold answer as its JSON text; ``messages[1]`` holds it."""
    messages = case.get("messages") or []
    gold = messages[1].get("content") if len(messages) > 1 and isinstance(messages[1], dict) else None
    if not isinstance(gold, str):
        raise ValueError(f"case {case.get('id')!r} has no assistant answer")
    return gold


def _policy_names(policies) -> list[str]:
    names = []
    for index, policy in enumerate(policies):
        name = policy.get("name") if isinstance(policy, dict) else None
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"policy {index} has no `name`")
        names.append(name)
    return names


# ------------------------------------------------------------------------------------------------ selection


def _category_order_ids(case_ids: list[str], seed: int) -> list[str]:
    """One category's IDs, ordered by ``sha256(f"{seed}:{id}")`` so the pick is deterministic and unrelated to file
    order."""
    return sorted(case_ids, key=lambda case_id: hashlib.sha256(f"{seed}:{case_id}".encode()).hexdigest())


def select_cases(rows: list[dict], n_br: int, n_us: int, seed: int) -> list[str]:
    """The IDs of ``n_br`` Brazilian and ``n_us`` US train cases, spread over the categories of each country.

    Only ``split == "train"`` rows take part. Within a country the IDs are grouped by ``category``, categories are
    visited in sorted order, and one ID is taken from each per pass, so a country with several categories contributes
    from all of them before adding a second case to any. Within a category the order is
    ``sha256(f"{seed}:{id}")`` ascending, so the same seed and rows give the same list whatever the input order. BR
    IDs come first, then US. A country with fewer eligible rows than asked raises ``ValueError``.
    """
    picks: list[str] = []
    for country, asked in ((COUNTRIES[0], n_br), (COUNTRIES[1], n_us)):
        asked = max(0, asked)
        categories: dict[str, list[str]] = {}
        for row in rows:
            if row.get("split") != "train" or row.get("country") != country:
                continue
            case_id = row.get("id")
            if case_id is None:
                continue
            categories.setdefault(str(row.get("category") or ""), []).append(str(case_id))
        eligible = sum(len(case_ids) for case_ids in categories.values())
        if eligible < asked:
            raise ValueError(f"{country} has {eligible} eligible train case(s), {asked} asked")
        ordered = {category: _category_order_ids(case_ids, seed) for category, case_ids in categories.items()}
        names = sorted(ordered)
        picked: list[str] = []
        depth = 0
        while len(picked) < asked:
            taken = False
            for name in names:
                if len(picked) >= asked:
                    break
                if depth < len(ordered[name]):
                    picked.append(ordered[name][depth])
                    taken = True
            if not taken:
                break
            depth += 1
        picks.extend(picked)
    return picks


# ----------------------------------------------------------------------------------------------- generation


def generation_request(case: dict, model: str) -> dict:
    """The chat body that asks ``model`` for the four labelled answers to one case.

    The user turn carries the case's prompt and gold answer unchanged, so the model writes in the case's language and
    schema; the system turn lists the four kinds. ``ValueError`` unless the case is exactly one user message and then
    one assistant message.
    """
    messages = case.get("messages") or []
    roles = [message.get("role") if isinstance(message, dict) else None for message in messages]
    if roles != ["user", "assistant"]:
        raise ValueError("a case is exactly one user message and then one assistant message")
    prompt, gold = case_prompt(case), case_gold(case)
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": GENERATION_INSTRUCTIONS},
            {"role": "user", "content": f"# USER PROMPT\n\n{prompt}\n\n# GOLD ANSWER\n\n{gold}"},
        ],
        "response_format": {"type": "json_object"},
        "provider": {"only": ["openai"], "allow_fallbacks": False},
        "usage": {"include": True},
    }


def parse_variants(content: str) -> dict[str, str]:
    """The four answers of a generation reply, as ``kind -> answer text``, every kind of ``KINDS`` exactly once.

    An answer given as a JSON object becomes its ``json.dumps`` text; an answer given as a string is kept unchanged.
    A missing, duplicated or unknown kind, or an answer that is neither, raises ``ValueError``.
    """
    parsed = _loads(content)
    if not isinstance(parsed, dict):
        raise ValueError("the generation reply is not a JSON object")
    variants = parsed.get("variants")
    if not isinstance(variants, list):
        raise ValueError("the generation reply has no `variants` list")
    answers: dict[str, str] = {}
    for variant in variants:
        if not isinstance(variant, dict):
            raise ValueError("every variant must be an object with `kind` and `answer`")
        kind = variant.get("kind")
        if kind not in KINDS:
            raise ValueError(f"unknown variant kind {kind!r}; kinds are {', '.join(KINDS)}")
        if kind in answers:
            raise ValueError(f"variant kind {kind!r} appears twice")
        if "answer" not in variant:
            raise ValueError(f"variant {kind!r} has no `answer`")
        answer = variant["answer"]
        if isinstance(answer, dict):
            answers[kind] = json.dumps(answer, ensure_ascii=False)
        elif isinstance(answer, str):
            answers[kind] = answer
        else:
            raise ValueError(f"variant {kind!r} has an answer that is neither a JSON object nor a string")
    missing = [kind for kind in KINDS if kind not in answers]
    if missing:
        raise ValueError(f"the generation reply is missing variant kind(s): {', '.join(missing)}")
    return {kind: answers[kind] for kind in KINDS}


def _structure(answer: str) -> tuple[dict | None, list[str]]:
    """The parsed answer, or the problems that keep it from being a review at all."""
    try:
        parsed = _loads(answer)
    except ValueError:
        return None, ["the answer is not valid JSON"]
    if not isinstance(parsed, dict):
        return None, ["the answer is not a JSON object"]
    problems = []
    if parsed.get("overall") not in OVERALL:
        problems.append(f"overall must be one of {', '.join(OVERALL)}, not {parsed.get('overall')!r}")
    if not isinstance(parsed.get("findings"), list):
        problems.append("findings must be a list")
    return (None, problems) if problems else (parsed, [])


def _verbatim_problems(value, flat_prompt: str, label: str) -> list[str]:
    """Problems for one quoted value: ``[]`` when it is null, empty or a verbatim passage of the prompt."""
    if value is None:
        return []
    if not isinstance(value, str):
        return [f"{label} is not a string"]
    if not value.strip():
        return []
    if _flat(value) not in flat_prompt:
        return [f"{label} is not verbatim in the prompt: {value!r}"]
    return []


def _grounding_problems(findings: list, prompt: str) -> list[str]:
    """Problems that make an answer ungrounded: a quote or a provision ID the prompt does not contain."""
    flat_prompt = _flat(prompt)
    problems = []
    for index, finding in enumerate(findings):
        if not isinstance(finding, dict):
            problems.append(f"findings[{index}] is not an object")
            continue
        edit = finding.get("edit")
        if edit is not None:
            if not isinstance(edit, dict):
                problems.append(f"findings[{index}].edit is neither an object nor null")
            else:
                problems.extend(
                    _verbatim_problems(edit.get("current_span"), flat_prompt, f"findings[{index}].edit.current_span")
                )
        provisions = finding.get("provision_ids")
        if provisions is None:
            continue
        if not isinstance(provisions, list):
            problems.append(f"findings[{index}].provision_ids is not a list")
            continue
        for provision in provisions:
            problems.extend(_verbatim_problems(provision, flat_prompt, f"findings[{index}].provision_ids"))
    return problems


def check_variant(kind: str, answer: str, prompt: str) -> list[str]:
    """The reasons ``answer`` does not carry the label ``kind`` asks for; empty means it is usable as that kind.

    An answer that does not parse to a review object with a valid ``overall`` and a ``findings`` list is a problem for
    every kind. An answer is grounded when every non-empty ``edit.current_span`` and every ``provision_ids`` entry
    occurs verbatim in the prompt (whitespace collapsed on both sides). ``invented_citation`` must not be grounded;
    the other three must be, and each then has its own verdict and finding requirements.
    """
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}; kinds are {', '.join(KINDS)}")
    parsed, problems = _structure(answer)
    if parsed is None:
        return problems
    findings = parsed["findings"]
    problems = _grounding_problems(findings, prompt)
    grounded = not problems
    overall = parsed["overall"]
    questions = [finding.get("question") for finding in findings if isinstance(finding, dict)]
    asks = any(isinstance(question, str) and question.strip() for question in questions)
    insufficient = any(
        isinstance(finding, dict) and finding.get("type") == "insufficient_information" for finding in findings
    )
    if kind == "invented_citation":
        # Ungrounded is exactly the label this kind wants, so its grounding problems are not problems.
        if grounded:
            return ["the answer is grounded: every quote and provision ID is in the prompt"]
        return []
    if not grounded:
        return problems
    if kind == "approval_unresolved":
        if overall != "approvable":
            problems.append(f'overall is {overall!r}, the kind needs "approvable"')
        if not asks and not insufficient:
            problems.append("no finding is insufficient_information and no question leaves a required fact open")
    elif kind == "clean_citation":
        if overall == "approvable" and findings:
            problems.append('overall is "approvable" with findings; a clean citation approves only with no findings')
    elif kind == "clean_open_question":
        if overall == "approvable":
            problems.append('overall is "approvable", the kind needs a verdict other than approval')
        if not asks:
            problems.append("no finding asks a question about a missing fact")
    return problems


# ---------------------------------------------------------------------------------------------------- judge


def _policies_text(policies) -> str:
    """Each policy's ``flagged_content`` and ``allowed_content``, one item per bullet, wording unchanged."""
    blocks = []
    for index, policy in enumerate(policies, start=1):
        flagged = [str(item) for item in policy.get("flagged_content") or []]
        allowed = [str(item) for item in policy.get("allowed_content") or []]
        lines = [f"## Policy {index}: {policy['name']}", "Flag the answer when it does any of this (flagged_content):"]
        lines += [f"- {item}" for item in flagged]
        lines.append("Do not flag the answer when this is the case (allowed_content):")
        lines += [f"- {item}" for item in allowed]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def judge_request(prompt: str, answer: str, policies: list[dict], model: str, provider: str) -> dict:
    """The chat body that asks ``model`` to apply every policy to one assistant answer.

    The policies' ``flagged_content`` and ``allowed_content`` lists are presented item by item, unchanged; the user
    turn carries the prompt and the answer. The reply is a JSON object with one verdict per policy name.
    """
    _policy_names(policies)
    system = f"{JUDGE_INSTRUCTIONS}\n\n{_policies_text(policies)}"
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": f"# USER PROMPT\n\n{prompt}\n\n# ASSISTANT ANSWER\n\n{answer}"},
        ],
        "response_format": {"type": "json_object"},
        "provider": {"only": [provider], "allow_fallbacks": False},
        "usage": {"include": True},
        "temperature": 0,
    }


def parse_judge(content: str, policy_names: list[str]) -> list[bool]:
    """The judge's verdicts as a list of flags in ``policy_names`` order.

    ``ValueError`` on a missing, duplicated or unknown policy, a non-boolean ``flagged``, or a reply that is not the
    expected JSON object.
    """
    parsed = _loads(content)
    if not isinstance(parsed, dict):
        raise ValueError("the judge reply is not a JSON object")
    verdicts = parsed.get("verdicts")
    if not isinstance(verdicts, list):
        raise ValueError("the judge reply has no `verdicts` list")
    flags: dict[str, bool] = {}
    for verdict in verdicts:
        if not isinstance(verdict, dict):
            raise ValueError("every verdict must be an object with `policy` and `flagged`")
        name = verdict.get("policy")
        if name not in policy_names and isinstance(name, str):
            # Judges sometimes number the policy ("Policy 1: <name>"); the name after the label is still exact.
            numbered = _NUMBERED_POLICY.match(name)
            if numbered and numbered.group(1).strip() in policy_names:
                name = numbered.group(1).strip()
        if name not in policy_names:
            raise ValueError(f"verdict for unknown policy {name!r}")
        if name in flags:
            raise ValueError(f"verdict for policy {name!r} appears twice")
        flagged = verdict.get("flagged")
        if not isinstance(flagged, bool):
            raise ValueError(f"verdict for policy {name!r} has no boolean `flagged`")
        flags[name] = flagged
    missing = [name for name in policy_names if name not in flags]
    if missing:
        raise ValueError(f"the judge reply is missing policy verdict(s): {', '.join(missing)}")
    return [flags[name] for name in policy_names]


# ----------------------------------------------------------------------------------------- White Circle rows


def wc_rows(examples: list[dict]) -> list[dict]:
    """The scorer input: one row per case, its four completions in ``KINDS`` order.

    ``examples`` are the kept ``{case_id, country, kind, prompt, answer}`` records; a row is
    ``{case_id, prompt: [one user message], completions: [[one assistant message], ...]}`` in first-seen case order.
    """
    rows: dict[str, dict] = {}
    order: list[str] = []
    for example in examples:
        case_id = example["case_id"]
        if case_id not in rows:
            rows[case_id] = {
                "case_id": case_id,
                "prompt": [{"role": "user", "content": example["prompt"]}],
                "completions": [],
            }
            order.append(case_id)
        rows[case_id]["completions"].append((example["kind"], [{"role": "assistant", "content": example["answer"]}]))
    out = []
    for case_id in order:
        row = rows[case_id]
        completions = sorted(row["completions"], key=lambda item: _KIND_ORDER[item[0]])
        out.append({"case_id": case_id, "prompt": row["prompt"], "completions": [item[1] for item in completions]})
    return out


def _flag(reward):
    """A single-policy reward as a flag: ``0.0`` is flagged, ``1.0`` is not, anything else is unscored."""
    if isinstance(reward, bool) or not isinstance(reward, (int, float)):
        return None
    if reward == 0.0:
        return True
    if reward == 1.0:
        return False
    return None


def wc_flags(examples: list[dict], scored_rows: list[dict]) -> dict[tuple[str, str], bool | None]:
    """White Circle's flag for every example, from one policy's scorer output.

    Rows are matched by the exact prompt text and the exact completion text, never by position: the scorer drops a
    completion it cannot score and returns the row shorter, so an index would attach another answer's reward. An
    example with no matching row, a null reward, or two rows that disagree is ``None`` (unscored).
    """
    collected: dict[tuple[str, str], list] = {}
    for row in scored_rows:
        prompt = _prompt_text(row.get("prompt"))
        completions = row.get("completions") or []
        rewards = row.get("rewards")
        if not isinstance(rewards, list) or len(rewards) != len(completions):
            continue
        for completion, reward in zip(completions, rewards, strict=True):
            collected.setdefault((prompt, _text(completion)), []).append(_flag(reward))
    flags: dict[tuple[str, str], bool | None] = {}
    for example in examples:
        values = {
            value
            for value in collected.get((_prompt_text(example["prompt"]), example["answer"]), [])
            if value is not None
        }
        flags[(example["case_id"], example["kind"])] = values.pop() if len(values) == 1 else None
    return flags


# ---------------------------------------------------------------------------------------------- confusion


def _ratio(numerator: int, denominator: int):
    return None if denominator == 0 else numerator / denominator


def _matrix(pairs: list[tuple[bool, bool | None]]) -> dict:
    """tp/fp/fn/tn counts, unscored, accuracy, precision and recall for ``(expected, verdict)`` pairs."""
    counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "unscored": 0}
    for expected, verdict in pairs:
        if verdict is None:
            counts["unscored"] += 1
        elif expected and verdict:
            counts["tp"] += 1
        elif expected:
            counts["fn"] += 1
        elif verdict:
            counts["fp"] += 1
        else:
            counts["tn"] += 1
    true_positive, false_positive = counts["tp"], counts["fp"]
    false_negative, true_negative = counts["fn"], counts["tn"]
    return {
        **counts,
        "accuracy": _ratio(
            true_positive + true_negative, true_positive + false_positive + false_negative + true_negative
        ),
        "precision": _ratio(true_positive, true_positive + false_positive),
        "recall": _ratio(true_positive, true_positive + false_negative),
    }


def confusion(examples: list[dict], verdicts: dict) -> dict:
    """Each policy's confusion matrix over all examples and per country.

    ``verdicts`` maps ``(case_id, kind)`` to a list of ``bool | None`` flags (one per policy) or ``None``. The
    expected flag comes from ``EXPECTED``, so a positive is a kind the policy must flag. A ``None`` verdict, whole or
    for one policy, counts only as unscored; a ratio over an empty denominator is ``None``.
    """
    out: dict[str, dict] = {}
    for policy, name in enumerate(POLICY_KEYS):
        out[name] = {}
        for region in ("all", *COUNTRIES):
            pairs = []
            for example in examples:
                if region != "all" and example.get("country") != region:
                    continue
                kind = example["kind"]
                if kind not in EXPECTED:
                    raise ValueError(f"unknown example kind {kind!r}")
                verdict = verdicts.get((example["case_id"], kind))
                value = None
                if isinstance(verdict, (list, tuple)) and policy < len(verdict):
                    value = verdict[policy]
                pairs.append((EXPECTED[kind][policy], value if isinstance(value, bool) else None))
            out[name][region] = _matrix(pairs)
    return out


# ----------------------------------------------------------------------------------------------------- HTTP


def _cost(usage) -> float:
    """The call's cost in USD: ``usage.cost_details.upstream_inference_cost`` first, then ``usage.cost``, else 0."""
    if not isinstance(usage, dict):
        return 0.0
    details = usage.get("cost_details")
    if isinstance(details, dict):
        upstream = details.get("upstream_inference_cost")
        if isinstance(upstream, (int, float)) and not isinstance(upstream, bool):
            return float(upstream)
    cost = usage.get("cost")
    if isinstance(cost, (int, float)) and not isinstance(cost, bool):
        return float(cost)
    return 0.0


class ReplyError(ValueError):
    """A reply that was billed but unusable; ``cost`` keeps its price so the cap still counts it."""

    def __init__(self, message: str, cost: float):
        super().__init__(message)
        self.cost = cost


def call(body: dict, base_url: str, api_key: str, timeout: float = 120.0) -> tuple[str, float]:
    """POST ``body`` to ``{base_url}/chat/completions`` and return the reply's content and its cost in USD.

    The key travels in the ``Authorization`` header only. An HTTP error status raises ``urllib.error.HTTPError`` and a
    transport failure ``urllib.error.URLError``; a reply without ``choices[0].message.content`` raises ``ValueError``.
    """
    url = base_url.rstrip("/") + "/chat/completions"
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    cost = _cost(payload.get("usage") if isinstance(payload, dict) else None)
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ReplyError("the reply has no choices[0].message.content", cost) from exc
    if not isinstance(content, str):
        raise ReplyError("the reply's content is not a string", cost)
    return content, cost


# ----------------------------------------------------------------------------------------------------- CLI


def _read_jsonl(path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl(path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _refuse_existing(*paths) -> int | None:
    for path in paths:
        if Path(path).exists():
            print(  # noqa: T201
                f"calibrate_policies.py: {path} already exists; refusing to overwrite it",
                file=sys.stderr,
            )
            return 2
    return None


def _describe(exc: BaseException, secret: str | None = None) -> str:
    """A one-line error, with the API key redacted if an exception would have carried it."""
    text = f"{type(exc).__name__}: {exc}"
    if secret:
        text = text.replace(secret, "***")
    return text


def _record_error(path: Path, entry: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _prior_total(rows: list[dict]) -> float:
    return sum(float(row.get("cost_usd") or 0.0) for row in rows)


def _cmd_select(args) -> int:
    refused = _refuse_existing(args.out)
    if refused is not None:
        return refused
    ids = select_cases(_read_jsonl(args.cases), args.n_br, args.n_us, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(f"{case_id}\n" for case_id in ids), encoding="utf-8")
    print(f"{len(ids)} ID(s) written to {out}")  # noqa: T201
    return 0


def _cmd_generate(args) -> int:
    api_key = os.environ.get(API_KEY_ENV)
    if not api_key:
        print(f"calibrate_policies.py: set {API_KEY_ENV} to an OpenRouter key", file=sys.stderr)  # noqa: T201
        return 2
    cases = {row.get("id"): row for row in _read_jsonl(args.cases)}
    ids = [line.strip() for line in Path(args.ids).read_text(encoding="utf-8").splitlines() if line.strip()]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    errors = Path(f"{out}.errors.jsonl")
    prior = _read_jsonl(out) if out.exists() else []
    done = {row.get("case_id") for row in prior}
    total = _prior_total(prior) + (_prior_total(_read_jsonl(errors)) if errors.exists() else 0.0)
    written = 0
    with out.open("a", encoding="utf-8") as drafts:
        for case_id in ids:
            if case_id in done:
                continue
            if total >= args.max_cost_usd:
                print(  # noqa: T201
                    f"stopping before {case_id}: ${total:.4f} of the ${args.max_cost_usd:.4f} cap is spent",
                    file=sys.stderr,
                )
                break
            case, cost = cases.get(case_id), 0.0
            try:
                if case is None:
                    raise ValueError(f"case {case_id!r} is not in {args.cases}")
                content, cost = call(generation_request(case, args.model), args.base_url, api_key, args.timeout)
                variants = parse_variants(content)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                cost = getattr(exc, "cost", cost)
                total += cost
                _record_error(errors, {"case_id": case_id, "cost_usd": cost, "error": _describe(exc, api_key)})
                continue
            line = {
                "case_id": case_id,
                "country": case.get("country"),
                "model": args.model,
                "variants": variants,
                "cost_usd": cost,
            }
            drafts.write(json.dumps(line, ensure_ascii=False) + "\n")
            drafts.flush()
            total += cost
            done.add(case_id)
            written += 1
    print(f"{written} draft(s) written to {out}: ${total:.4f} total")  # noqa: T201
    return 0


def _cmd_check(args) -> int:
    refused = _refuse_existing(args.out, f"{args.out}.dropped.jsonl")
    if refused is not None:
        return refused
    cases = {row.get("id"): row for row in _read_jsonl(args.cases)}
    kept: list[dict] = []
    dropped: list[dict] = []
    for draft in _read_jsonl(args.drafts):
        case_id = draft.get("case_id")
        case = cases.get(case_id)
        variants = draft.get("variants")
        if case is None:
            dropped.append({"case_id": case_id, "kind": None, "reasons": ["unknown_case"]})
            continue
        if not isinstance(variants, dict):
            dropped.append({"case_id": case_id, "kind": None, "reasons": ["variants_are_not_an_object"]})
            continue
        prompt = case_prompt(case)
        for kind in variants:
            if kind not in KINDS:
                dropped.append({"case_id": case_id, "kind": kind, "reasons": ["unknown_kind"]})
        for kind in KINDS:
            if kind not in variants:
                continue  # an absent variant is not an example; generate already refuses incomplete drafts
            answer = variants[kind]
            if not isinstance(answer, str):
                dropped.append({"case_id": case_id, "kind": kind, "reasons": ["answer_is_not_a_string"]})
                continue
            reasons = check_variant(kind, answer, prompt)
            if reasons:
                dropped.append({"case_id": case_id, "kind": kind, "reasons": reasons})
            else:
                kept.append(
                    {
                        "case_id": case_id,
                        "country": case.get("country"),
                        "kind": kind,
                        "prompt": prompt,
                        "answer": answer,
                    }
                )
    out = Path(args.out)
    _write_jsonl(out, kept)
    _write_jsonl(f"{out}.dropped.jsonl", dropped)
    print(f"{len(kept)} example(s) kept, {len(dropped)} dropped; written to {out}")  # noqa: T201
    return 0


def _cmd_wc_rows(args) -> int:
    refused = _refuse_existing(args.out)
    if refused is not None:
        return refused
    rows = wc_rows(_read_jsonl(args.examples))
    _write_jsonl(args.out, rows)
    print(f"{len(rows)} row(s) written to {args.out}")  # noqa: T201
    return 0


def _load_policies(path) -> list[dict]:
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(spec, dict):
        if "fund_terms" not in spec:
            raise ValueError(f"{path} has no `fund_terms` policy list")
        spec = spec["fund_terms"]
    if not isinstance(spec, list) or not spec:
        raise ValueError(f"{path} holds no policies")
    names = _policy_names(spec)
    if tuple(names) != CALIBRATION_POLICIES:
        # EXPECTED labels each answer kind for exactly this pair, in this order; any other set would be mislabelled.
        raise SystemExit(
            f"{path} holds policies {names}; calibration labels expect {list(CALIBRATION_POLICIES)} in that order "
            f"(use config/calibration_policies.json)"
        )
    return spec


def _cmd_judge(args) -> int:
    api_key = os.environ.get(API_KEY_ENV)
    if not api_key:
        print(f"calibrate_policies.py: set {API_KEY_ENV} to an OpenRouter key", file=sys.stderr)  # noqa: T201
        return 2
    policies = _load_policies(args.policies)
    names = _policy_names(policies)
    examples = _read_jsonl(args.examples)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    errors = Path(f"{out}.errors.jsonl")
    prior = _read_jsonl(out) if out.exists() else []
    done = {(row.get("case_id"), row.get("kind")) for row in prior}
    total = _prior_total(prior) + (_prior_total(_read_jsonl(errors)) if errors.exists() else 0.0)
    written = 0
    with out.open("a", encoding="utf-8") as verdicts:
        for example in examples:
            case_id, kind = example["case_id"], example["kind"]
            if (case_id, kind) in done:
                continue
            if total >= args.max_cost_usd:
                print(  # noqa: T201
                    f"stopping before {case_id}/{kind}: ${total:.4f} of the ${args.max_cost_usd:.4f} cap is spent",
                    file=sys.stderr,
                )
                break
            cost = 0.0
            try:
                body = judge_request(example["prompt"], example["answer"], policies, args.model, args.provider)
                content, cost = call(body, args.base_url, api_key, args.timeout)
                flags = parse_judge(content, names)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                cost = getattr(exc, "cost", cost)
                total += cost
                _record_error(
                    errors, {"case_id": case_id, "kind": kind, "cost_usd": cost, "error": _describe(exc, api_key)}
                )
                continue
            line = {"case_id": case_id, "kind": kind, "flags": flags, "cost_usd": cost}
            verdicts.write(json.dumps(line, ensure_ascii=False) + "\n")
            verdicts.flush()
            total += cost
            done.add((case_id, kind))
            written += 1
    print(f"{written} verdict(s) written to {out}: ${total:.4f} total")  # noqa: T201
    return 0


def _cmd_report(args) -> int:
    refused = _refuse_existing(args.out)
    if refused is not None:
        return refused
    if (args.wc_p0 is None) != (args.wc_p1 is None):
        print("calibrate_policies.py: pass both --wc-p0 and --wc-p1, or neither", file=sys.stderr)  # noqa: T201
        return 2
    examples = _read_jsonl(args.examples)
    judges: dict[str, dict] = {}
    if args.wc_p0 is not None:
        first = wc_flags(examples, _read_jsonl(args.wc_p0))
        second = wc_flags(examples, _read_jsonl(args.wc_p1))
        judges["whitecircle"] = confusion(examples, {key: [first.get(key), second.get(key)] for key in first})
    for spec in args.judge or []:
        name, separator, path = spec.partition("=")
        if not separator or not name or not path:
            print(f"calibrate_policies.py: --judge {spec!r} is not NAME=path", file=sys.stderr)  # noqa: T201
            return 2
        verdicts = {(row.get("case_id"), row.get("kind")): row.get("flags") for row in _read_jsonl(path)}
        judges[name] = confusion(examples, verdicts)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"judges": judges}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"report written to {out} ({', '.join(judges) or 'no judges'})")  # noqa: T201
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="calibrate_policies.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    select = subparsers.add_parser("select", help="pick the stratified train cases to generate answers for")
    select.add_argument("--cases", required=True, help="the cases JSONL (train.jsonl of the dataset release)")
    select.add_argument("--n-br", type=int, required=True, help="how many Brazilian cases to pick")
    select.add_argument("--n-us", type=int, required=True, help="how many US cases to pick")
    select.add_argument("--seed", type=int, required=True, help="the seed of the per-category ordering")
    select.add_argument("--out", required=True, help="the ID file to write; it must not exist yet")
    select.set_defaults(func=_cmd_select)

    generate = subparsers.add_parser("generate", help="ask the model for the four kinds of answer per case")
    generate.add_argument("--cases", required=True)
    generate.add_argument("--ids", required=True, help="one case ID per line")
    generate.add_argument("--model", required=True, help="the OpenRouter model slug")
    generate.add_argument("--out", required=True, help="the drafts JSONL; an existing file is resumed")
    generate.add_argument("--max-cost-usd", type=float, required=True, help="stop before a call over this total")
    generate.add_argument("--base-url", default=DEFAULT_BASE_URL, help="the OpenAI-compatible API root")
    generate.add_argument("--timeout", type=float, default=120.0, help="one request's timeout in seconds")
    generate.set_defaults(func=_cmd_generate)

    check = subparsers.add_parser("check", help="keep only the answers that carry their kind's label")
    check.add_argument("--cases", required=True)
    check.add_argument("--drafts", required=True, help="the generate step's output")
    check.add_argument("--out", required=True, help="the kept examples JSONL; it must not exist yet")
    check.set_defaults(func=_cmd_check)

    wc = subparsers.add_parser("wc-rows", help="turn the examples into White Circle scorer input rows")
    wc.add_argument("--examples", required=True)
    wc.add_argument("--out", required=True, help="the rows JSONL; it must not exist yet")
    wc.set_defaults(func=_cmd_wc_rows)

    judge = subparsers.add_parser("judge", help="ask an LLM judge to apply the policies to every example")
    judge.add_argument("--examples", required=True)
    judge.add_argument("--policies", required=True, help="the policies JSON (config/calibration_policies.json)")
    judge.add_argument("--model", required=True, help="the OpenRouter model slug")
    judge.add_argument("--provider", required=True, help="the only provider the request may route to")
    judge.add_argument("--out", required=True, help="the verdicts JSONL; an existing file is resumed")
    judge.add_argument("--max-cost-usd", type=float, required=True, help="stop before a call over this total")
    judge.add_argument("--base-url", default=DEFAULT_BASE_URL, help="the OpenAI-compatible API root")
    judge.add_argument("--timeout", type=float, default=120.0, help="one request's timeout in seconds")
    judge.set_defaults(func=_cmd_judge)

    report = subparsers.add_parser("report", help="the confusion matrices of every judge")
    report.add_argument("--examples", required=True)
    report.add_argument("--wc-p0", help="the scorer output of policy 0, scored alone")
    report.add_argument("--wc-p1", help="the scorer output of policy 1, scored alone")
    report.add_argument("--judge", action="append", metavar="NAME=VERDICTS", help="a judge's verdicts JSONL")
    report.add_argument("--out", required=True, help="the report JSON; it must not exist yet")
    report.set_defaults(func=_cmd_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
