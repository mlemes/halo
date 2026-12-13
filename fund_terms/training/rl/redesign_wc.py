# SPDX-License-Identifier: Apache-2.0
"""Build and verify offline White Circle requests and receipts."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from pathlib import Path

from audited_rl import POLICIES as OLD_POLICIES
from audited_score import _parse as parse_answer
from audited_wc import CONTEXT, DOCUMENT, RULE, digest, evidence_packets, normalized_id
from citations import valid_provision_id
from wc_views import MAX_MESSAGE_BYTES, split_text

from halo.rewards.scorers.base import ScoreResult
from halo.rewards.terms import View, WhiteCircleTerm, metric_key

POLICIES = ("unhelpful", "contradicted")
CONDITIONS = ("old_original", "new_original", "new_excerpt")
SELECTORS = dict(zip(CONDITIONS, ("audited_original", "audited_original", "verified_excerpt"), strict=True))
CONFIG = Path(__file__).with_name("config")
PINS = {
    "v6-white-circle-policy-2.json": "8e5c912166c75af9a0ac171ae740da2721a7afae2eb97e0e81e94635618bc503",
    "redesign_policies.json": "c5996a1a2aea0426babc6c172f85194ab59118c7c8a50adb7a0d8ca3433d15e1",
}
DEPLOYMENT_FIELDS = ("project", "environment", "region", "condition", "condition_id", "target", "view", "dry_run")
REVIEW_DATE = re.compile(r"^(?:Review date|Data de revisão):[ \t]*\d{4}-\d{2}-\d{2}[ \t]*$", re.MULTILINE)
SECTION_HEADING = re.compile(r"^[ \t]*#", re.MULTILINE)
RULE_METADATA = re.compile(
    r"^[ \t]*(?:#+[ \t]+|(?:Effective|In force|Valid from|Vigência|Em vigor|Versão)\b|"
    r"\[(?:wording applicable at the review date[ \t]*\|[ \t]*version|"
    r"redação aplicável à data de revisão[ \t]*\|[ \t]*versão):).*$",
    re.MULTILINE | re.IGNORECASE,
)
QUOTED_TEXT = re.compile(r'"([^"\n]+)"|“([^”\n]+)”')


@dataclass(frozen=True)
class VerifiedReceipt:
    flags: dict[str, bool]
    event_ids: tuple[str, ...]
    events: int
    retries: int
    cost_microusd: int
    user_bytes: int
    assistant_bytes: int
    message_bytes: int
    attempted_message_bytes: int
    messages_sha256: tuple[str, ...]
    first_sent_at: datetime
    last_sent_at: datetime


def canonical_bytes(value) -> bytes:
    """Encode the actual canonical UTF-8 JSON message representation."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def require_fields(value, fields, name):
    if not isinstance(value, dict) or value.keys() != set(fields):
        raise ValueError(f"{name} must contain exactly {', '.join(sorted(fields))}")
    return value


def require_text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be nonblank text")
    return value


def require_count(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def require_utc(value) -> datetime:
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z", value):
        raise ValueError("observation, scoring and lock times must be UTC timestamps")
    return datetime.fromisoformat(value)


def policy_reward(reward, flags) -> float:
    """Subtract 0.20 once for either policy from a finite unit reward."""
    if type(reward) not in (int, float) or not 0 <= reward <= 1 or not math.isfinite(reward):
        raise ValueError("reward must be a finite number in [0, 1]")
    require_fields(flags, POLICIES, "policy flags")
    if any(type(flag) is not bool for flag in flags.values()):
        raise ValueError("policy flags must be strict booleans")
    return max(0.0, reward - 0.20 * any(flags.values()))


def policy_text(condition: str) -> dict:
    """Read the exact pinned definitions for a scoring condition."""
    if condition not in CONDITIONS:
        raise ValueError("unknown policy condition")
    old = condition == "old_original"
    name, group, keys = (
        ("v6-white-circle-policy-2.json", "audited_review", OLD_POLICIES)
        if old
        else ("redesign_policies.json", "redesign_review", POLICIES)
    )
    directory = CONFIG.parents[2] / "results" if old else CONFIG
    raw = (directory / name).read_bytes()
    if sha256(raw).hexdigest() != PINS[name]:
        raise ValueError("policy file differs from the exact text pin")
    return dict(zip(keys, json.loads(raw)[group], strict=True))


def _term(identity):
    return WhiteCircleTerm(
        environment_id=identity["environment"],
        region=identity["region"],
        policies=tuple(identity["policy_ids"].values()),
        view=View.FULL,
        name="audited_review" if identity["condition"] == "old_original" else "redesign_review",
    )


def validate_identity(identity: dict) -> dict:
    """Verify the independently supplied deployment pin and return its pinned policy text."""
    require_fields(identity, (*DEPLOYMENT_FIELDS, "policy_ids", "policy_sha256", "evidence_selector"), "identity")
    for field in DEPLOYMENT_FIELDS:
        if field != "dry_run":
            require_text(identity[field], field)
    condition = identity["condition"]
    spec = policy_text(condition)
    require_fields(identity["policy_ids"], spec, "policy IDs")
    term = _term(identity)
    if (
        identity["target"] != "assistant"
        or identity["view"] != term.view.value
        or identity["dry_run"] is not True
        or identity["evidence_selector"] != SELECTORS[condition]
        or identity["policy_sha256"] != digest(spec)
    ):
        raise ValueError("identity differs from assistant-only FULL dry-run, evidence selector or policy text pin")
    return spec


def _span(raw, prompt, name):
    require_fields(raw, ("start", "end", "text"), name)
    start = require_count(raw["start"], f"{name} start")
    end = require_count(raw["end"], f"{name} end")
    if (
        not start < end <= len(prompt)
        or (start and prompt[start - 1] != "\n")
        or (end < len(prompt) and prompt[end - 1] != "\n")
        or require_text(raw["text"], name) != prompt[start:end]
    ):
        raise ValueError(f"{name} offsets must reproduce complete lines from the full prompt")
    return start, end


def _spans(raw, prompt, name):
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{name} requires ordered, nonempty spans")
    items = [_span(item, prompt, name) for item in raw]
    if any(left[1] > right[0] for left, right in zip(items, items[1:], strict=False)):
        raise ValueError(f"{name} spans overlap or are out of order")
    return items


def _require_coverage(spans, start, end, name):
    for left, right in spans:
        if left <= start < right:
            start = right
        if start >= end:
            return
    raise ValueError(f"excerpt is missing coverage for {name}")


def printed_sections(prompt, start, end, *, regulatory=False):
    markers = list(RULE.finditer(prompt, start, end))
    sections = {}
    for index, marker in enumerate(markers):
        stop = markers[index + 1].start() if index + 1 < len(markers) else end
        if regulatory and (heading := SECTION_HEADING.search(prompt, marker.end(), stop)):
            stop = heading.start()
        sections.setdefault(marker[1], []).append((marker.start(), stop, prompt[marker.end() : stop]))
    return sections


def _verify_rule_coverage(pid, sections, selected):
    parents = [key for key in sections if pid == key or pid.startswith(key + "-")]
    if not parents:
        return False
    parent = max(parents, key=len)
    versions = sections[parent]
    if not any(valid_provision_id(pid, {parent: text}) for _, _, text in versions):
        return False
    for start, stop, _ in versions:
        _require_coverage(selected, start, stop, f"all supplied versions of {parent}")
    return True


def _verify_finding(prompt, finding, review, selected, doc_start, doc_end, rules, doc_sections):
    require_fields(review, ("source", "rules"), "finding coverage")
    source = _spans(review["source"], prompt, "finding source")
    if any(start < doc_start or end > doc_end for start, end in source):
        raise ValueError("finding source must be within the filing text")
    if finding["type"] == "internal_inconsistency" and len({prompt[a:b].strip() for a, b in source}) < 2:
        raise ValueError("internal conflict requires distinct source spans for both sides")
    for start, end in source:
        _require_coverage(selected, start, end, "finding source")
    for evidence_id in {finding["clause_id"], *finding["document_evidence_ids"]}:
        for start, stop, _ in doc_sections.get(normalized_id(evidence_id), ()):
            _require_coverage(source, start, stop, "printed filing evidence")
    edit = finding["edit"]
    quoted = [
        match[1] or match[2]
        for text in (finding["explanation"], finding["question"] or "")
        for match in QUOTED_TEXT.finditer(text)
    ]
    if edit is not None:
        quoted.append(edit["current_span"])
    document = prompt[doc_start:doc_end]
    for passage in quoted:
        if passage in document and not any(passage in prompt[a:b] for a, b in source):
            raise ValueError("finding source omitted a quoted filing passage or current edit span")
    reviewed_rules = review["rules"]
    if not isinstance(reviewed_rules, list):
        raise ValueError("reviewed rules must be a list")
    required = {normalized_id(require_text(rule, "reviewed rule")) for rule in reviewed_rules}
    cited = {normalized_id(rule) for rule in finding["provision_ids"]}
    if finding["type"] == "regulatory_violation" and not (required or cited):
        raise ValueError("regulatory finding requires applicable rule evidence")
    unresolved = {rule for rule in required | cited if not _verify_rule_coverage(rule, rules, selected)}
    if unresolved & required:
        raise ValueError(f"excerpt reviewer cites unresolved rules {sorted(unresolved & required)!r}")
    return unresolved


def verify_excerpt(prompt: str, answer: str, excerpt: dict) -> list[str]:
    """Check an independent coverage review, then derive shorter user messages from exact prompt offsets.

    The review lists selected spans and, per finding, the full-prompt source spans and relevant rule IDs.
    Relevance of aliased or uncited evidence is supplied by the reviewer. Offsets index Unicode code points.
    """
    require_fields(excerpt, ("reviewer", "prompt_sha256", "answer_sha256", "spans", "findings"), "excerpt review")
    require_text(excerpt["reviewer"], "excerpt reviewer")
    if excerpt["prompt_sha256"] != digest(prompt) or excerpt["answer_sha256"] != digest(answer):
        raise ValueError("excerpt review binds to a different full prompt or answer")
    parsed = parse_answer(answer)
    reviews = excerpt["findings"]
    if parsed is None or not isinstance(reviews, list) or len(reviews) != len(parsed["findings"]):
        raise ValueError("excerpt requires coverage for every finding in a valid audited answer")
    contexts = list(CONTEXT.finditer(prompt))
    documents = list(DOCUMENT.finditer(prompt))
    dates = list(REVIEW_DATE.finditer(prompt))
    if (
        len(contexts) != 1
        or len(documents) != 1
        or len(dates) != 1
        or not contexts[0].end() < documents[0].start() < dates[0].start()
        or prompt[dates[0].end() :].strip()
    ):
        raise ValueError("excerpt requires unambiguous regulatory, filing and review-date boundaries")
    context, document, date = contexts[0], documents[0], dates[0]
    english = context[0] == "[REGULATORY CONTEXT]"
    if english != (document[0] == "[DOCUMENT]") or english != date[0].startswith("Review date"):
        raise ValueError("excerpt section languages disagree")
    selected = _spans(excerpt["spans"], prompt, "excerpt")
    rules = printed_sections(prompt, context.end(), document.start(), regulatory=True)
    doc_start, doc_end = document.end() + 1, date.start()
    doc_sections = printed_sections(prompt, doc_start, doc_end)
    first_rule = min((versions[0][0] for versions in rules.values()), default=document.start())
    _require_coverage(selected, 0, first_rule, "instructions and context introduction")
    _require_coverage(selected, document.start(), doc_start, "filing header")
    _require_coverage(selected, doc_end, len(prompt), "review date")
    for match in RULE_METADATA.finditer(prompt, context.end(), document.start()):
        _require_coverage(selected, match.start(), match.end(), "regulatory applicability metadata")
    if not parsed["findings"]:
        _require_coverage(selected, doc_start, doc_end, "filing for an answer with no findings")
    unresolved = set()
    for finding, review in zip(parsed["findings"], reviews, strict=True):
        unresolved.update(_verify_finding(prompt, finding, review, selected, doc_start, doc_end, rules, doc_sections))
    runs = []
    for start, end in selected:
        if runs and runs[-1][1] == start:
            runs[-1] = (runs[-1][0], end)
        else:
            runs.append((start, end))
    messages = [part for start, end in runs for part in split_text(prompt[start:end], MAX_MESSAGE_BYTES - 1)]
    if unresolved:
        note = "Unresolved provision IDs: " + json.dumps(sorted(unresolved), ensure_ascii=False)
        messages.extend(split_text(note, MAX_MESSAGE_BYTES - 1))
    return messages


def _conversation(parts, answer):
    return [{"role": "user", "content": part} for part in parts] + [{"role": "assistant", "content": answer}]


def _messages(prompt, answer, identity, excerpt):
    if not isinstance(answer, str):
        raise ValueError("answer must be an assistant string")
    require_text(prompt, "full prompt")
    condition = identity["condition"]
    if not answer.strip():
        if excerpt is not None:
            raise ValueError("blank answers require a null excerpt and receipt")
        return []
    original = evidence_packets(prompt, answer)
    conversations = [_conversation(packet, answer) for packet in original]
    if condition == "new_excerpt":
        # A malformed or finding-free answer has no safe finding-level selector.
        if isinstance(excerpt, dict) and excerpt.get("mode") == "full_source":
            require_fields(excerpt, ("mode", "reviewer", "prompt_sha256", "answer_sha256"), "full source review")
            require_text(excerpt["reviewer"], "coverage reviewer")
            if excerpt["prompt_sha256"] != digest(prompt) or excerpt["answer_sha256"] != digest(answer):
                raise ValueError("full source review differs from the prompt or answer")
            parsed = parse_answer(answer)
            if parsed is not None and parsed["findings"]:
                raise ValueError("full source mode requires a malformed or finding-free answer")
            return [_conversation(split_text(prompt, MAX_MESSAGE_BYTES - 1), answer)]
        snippets = verify_excerpt(prompt, answer, excerpt)
        excerpt_bytes = sum(len(text.encode()) for text in snippets)
        original_bytes = sum(len(text.encode()) for packet in original for text in packet)
        trimmed = _conversation(snippets, answer)
        if excerpt_bytes >= min(len(prompt.encode()), original_bytes) or len(canonical_bytes(trimmed)) >= sum(
            len(canonical_bytes(packet)) for packet in conversations
        ):
            raise ValueError("excerpt must reduce UTF-8 evidence and serialized message bytes")
        return [trimmed]
    if excerpt is not None:
        raise ValueError("original evidence requires a null excerpt")
    return conversations


def build_request(prompt: str, answer: str, identity: dict, *, excerpt: dict | None = None) -> dict:
    """Build local message arrays and their receipt pins without contacting the scorer."""
    spec = validate_identity(identity)
    messages = _messages(prompt, answer, identity, excerpt)
    message_pins = [digest(packet) for packet in messages]
    return {
        "policy_text": spec,
        "messages": messages,
        "messages_sha256": message_pins,
        "request_sha256": digest([identity, digest(prompt), digest(answer), message_pins, excerpt]),
    }


def _read_decisions(raw, policy_ids):
    if not isinstance(raw, list) or len(raw) != len(policy_ids):
        raise ValueError("successful packet requires all raw policy decisions")
    flags = {}
    by_id = {value: key for key, value in policy_ids.items()}
    for decision in raw:
        require_fields(decision, ("policy_id", "flagged"), "raw policy decision")
        key = by_id.get(require_text(decision["policy_id"], "returned policy ID"))
        if key is None or key in flags or type(decision["flagged"]) is not bool:
            raise ValueError("foreign, duplicate or unresolved raw policy decision")
        flags[key] = decision["flagged"]
    return flags


def _verify_score(result: ScoreResult, flags, policy_keys, aggregate_key):
    require_fields(result.metrics, (*policy_keys.values(), aggregate_key), "score_one metrics")
    expected = {policy_keys[name]: flag for name, flag in flags.items()}
    expected[aggregate_key] = any(flags.values())
    for key, flagged in expected.items():
        value = result.metrics[key]
        if type(value) not in (int, float) or value != int(flagged):
            raise ValueError("score_one policy or aggregate metric differs from the raw decisions")
    score = result.score
    if type(score) not in (int, float) or score != 1.0 - sum(flags.values()) / len(flags):
        raise ValueError("score_one score differs from the fraction of policies passed")


def _record_event_id(value, seen):
    event_id = require_text(value, "event ID")
    if event_id != event_id.strip():
        raise ValueError("event ID has surrounding whitespace")
    if event_id in seen:
        raise ValueError("duplicate event ID")
    seen.add(event_id)
    return event_id


def _verify_event(event, expected, messages, attempt, final, policy_ids, policy_keys, aggregate_key, seen):
    require_fields(
        event,
        (
            *expected,
            "event_id",
            "attempt",
            "sent_at",
            "status",
            "cost_microusd",
            "message_events",
            "decisions",
            "score",
            "metrics",
        ),
        "scoring attempt",
    )
    if canonical_bytes({key: event[key] for key in expected}) != canonical_bytes(expected):
        raise ValueError("scoring event deployment or message/request digest differs")
    if require_count(event["attempt"], "attempt") != attempt:
        raise ValueError("missing or reordered scoring attempt")
    event_ids = [_record_event_id(event["event_id"], seen)]
    sent = event["message_events"]
    if not isinstance(sent, list) or not 1 <= len(sent) <= len(messages) or (final and len(sent) != len(messages)):
        raise ValueError("message event coverage differs from packet")
    for record, message in zip(sent, messages[: len(sent)], strict=True):
        require_fields(record, ("event_id", "message_sha256"), "message event")
        if record["message_sha256"] != digest(message):
            raise ValueError("message event digest differs or events are reordered")
        event_ids.append(_record_event_id(record["event_id"], seen))
    cost = require_count(event["cost_microusd"], "event cost in micro-USD")
    if final and event["status"] == "succeeded":
        flags = _read_decisions(event["decisions"], policy_ids)
        _verify_score(ScoreResult(event["score"], event["metrics"]), flags, policy_keys, aggregate_key)
    elif (
        not final
        and event["status"] == "retryable_error"
        and all(event[field] is None for field in ("decisions", "score", "metrics"))
    ):
        flags = None
    else:
        raise ValueError("scoring attempt is unresolved or retry history differs")
    return event_ids, len(sent), cost, flags


def verify_receipt(
    prompt: str, answer: str, receipt: dict | None, identity: dict, *, excerpt: dict | None = None
) -> VerifiedReceipt | None:
    """Verify a pinned offline receipt and return aggregated flags, or None for a blank answer.

    Supply the expected deployment independently, with service logs for the dry-run condition, ordered
    message events, retries and cost, and the Halo score_one result for each packet. Local verification
    cannot authenticate their origin. Use globally scoped log IDs for attempts and message events.
    The event budget counts only the message sends, including partial sends on failed attempts.
    """
    request = build_request(prompt, answer, identity, excerpt=excerpt)
    if not request["messages"]:
        if receipt is not None:
            raise ValueError("blank answers require a null receipt")
        return None

    receipt = require_fields(receipt, ("identity", "policy_text", "request_sha256", "packets"), "receipt")
    spec = request["policy_text"]
    if canonical_bytes(receipt["identity"]) != canonical_bytes(identity) or receipt["policy_text"] != spec:
        raise ValueError("receipt deployment identity or exact policy text differs")
    if receipt["request_sha256"] != request["request_sha256"]:
        raise ValueError("receipt request digest differs")
    packets = receipt["packets"]
    if not isinstance(packets, list) or len(packets) != len(request["messages"]):
        raise ValueError("receipt packet coverage differs")
    event_ids = []
    seen = set()
    event_count = cost = retries = user_bytes = assistant_bytes = message_bytes = attempted_message_bytes = 0
    flags = dict.fromkeys(spec, False)
    deployment = {key: identity[key] for key in DEPLOYMENT_FIELDS}
    policy_ids = identity["policy_ids"]
    term = _term(identity)
    policy_keys = {name: metric_key(term, policy_id) for name, policy_id in policy_ids.items()}
    aggregate_key = metric_key(term, "flagged")
    sent_times = []
    for packet, messages, pin in zip(packets, request["messages"], request["messages_sha256"], strict=True):
        events = require_fields(packet, ("events",), "receipt packet")["events"]
        if not isinstance(events, list) or not events:
            raise ValueError("receipt packet has no scoring events")
        expected = {"deployment": deployment, "request_sha256": request["request_sha256"], "messages_sha256": pin}
        sent_messages = [message for message in messages if message["content"].strip()]
        for attempt, event in enumerate(events, start=1):
            ids, sent, event_cost, decisions = _verify_event(
                event,
                expected,
                sent_messages,
                attempt,
                attempt == len(events),
                policy_ids,
                policy_keys,
                aggregate_key,
                seen,
            )
            sent_at = require_utc(event["sent_at"])
            if sent_times and sent_at < sent_times[-1]:
                raise ValueError("scoring attempt times are out of order")
            sent_times.append(sent_at)
            event_ids.extend(ids)
            event_count += sent
            cost += event_cost
            attempted_message_bytes += len(canonical_bytes(sent_messages[:sent]))
            if decisions is not None:
                flags = {key: flags[key] or decisions[key] for key in flags}
        retries += len(events) - 1
        user_bytes += sum(len(message["content"].encode()) for message in messages[:-1])
        assistant_bytes += len(answer.encode())
        message_bytes += len(canonical_bytes(messages))
    return VerifiedReceipt(
        flags,
        tuple(event_ids),
        event_count,
        retries,
        cost,
        user_bytes,
        assistant_bytes,
        message_bytes,
        attempted_message_bytes,
        tuple(request["messages_sha256"]),
        sent_times[0],
        sent_times[-1],
    )
