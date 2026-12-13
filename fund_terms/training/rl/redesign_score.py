# SPDX-License-Identifier: Apache-2.0
"""Opt-in finding scorer with source-specific quotes and reviewed action variants."""

import re
import unicodedata

from audited_score import MISSING, _action, _ids, _match, _match_marked, _normal, _parse
from audited_wc import CONTEXT, DOCUMENT, RULE, digest, normalized_id
from citations import valid_provision_id
from redesign_wc import RULE_METADATA, printed_sections

_QUOTE = re.compile(r"""“([^”]+)”|«([^»]+)»|‘([^’]+)’|"([^"\n]+)"|(?<!\w)'([^'\n]+)'(?!\w)|`([^`\n]+)`""")
_CLAUSE_BREAK = re.compile(r"\n|[!?;]|(?<!\b[A-Z])(?<!\b(?i:art))\.(?=\s+[A-ZÀ-Ü])")
_DATE_FOOTER = re.compile(r"\n[ \t]*(?:Review date|Data de revisão):[ \t]*(\d{4}-\d{2}-\d{2})\s*\Z")
_HEADING = re.compile(r"^#", re.MULTILINE)
_ARTICLE_HEADING = re.compile(r"^\s*(?:Art\.|Artigo|Article)[ \t]+\d", re.MULTILINE | re.IGNORECASE)
_ITEM = re.compile(r"\(([a-zA-Z0-9]+)\)")
_ROMAN = re.compile(r"(?=[ivxlcdm]+\Z)m{0,3}(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})", re.IGNORECASE)
_ROMAN_DIGITS = dict(zip("ivxlcdm", (1, 5, 10, 50, 100, 500, 1000), strict=True))
_FILING = (
    r"(?:(?:offering|fund|registration)\s+(?:terms|materials|statement)|"
    r"filing|documento?|prospect[ou]s?|regulamento|estatuto|clause|clausula|terms)"
)
_RULE = (
    r"(?:regulatory\s+(?:context|text)|contexto\s+regulatorio|"
    r"rule|regra|norma|provision|dispositivo|resolucao|resolution|"
    r"section|secao|article|artigo|art|law|lei|CVM|SEC)"
)
_SOURCE = re.compile(rf"\b(?:(?P<filing>{_FILING})|(?P<rule>{_RULE}))\b", re.IGNORECASE)
_SPEECH = (
    r"\b(?:say(?:s|ing)?|said|stat(?:e[sd]?|ing)|read(?:s|ing)?|quot(?:e[sd]?|ing)|"
    r"provides?|specif(?:ies|y)|requires?|permits?|includes?|contains?|stipulates?|refers?\s+to|"
    r"diz|dizem|afirma|consta|preve|estabelece|determina|exige|permite|"
    r"dispoe|declara|inclui|contem|transcreve|cita|menciona|informa|refere-se\s+a)\b"
)
_NONLITERAL = (
    r"\b(?:(?:i|we)\s+(?:propose|suggest|recommend)|proponho|propomos|sugiro|sugerimos|"
    r"(?:should|would|could)\s+(?:say|read|state|replace|amend)|"
    r"deveria\s+(?:dizer|prever|constar)|deve passar a)\b|"
    r"^\s*(?:(?:proposed|suggested|replacement) wording|redacao (?:proposta|sugerida)|nova redacao)\s*:\s*$|"
    r"^\s*(?:replace\b.*\bwith|rewrite\b.*\bas|amend\b.*\bto|substitu(?:a|ir)\b.*\bpor)\s*:?\s*$"
)
_CUE = re.compile(rf"(?P<literal>{_SPEECH}|\b(?:verbatim|literalmente)\b)|(?P<nonliteral>{_NONLITERAL})")
_ACCORDING = re.compile(r"\b(?:according to|as per|pursuant to|conforme|segundo|nos termos d[aoe]|de acordo com)\b")
_SUFFIX = re.compile(
    rf"^\s*[,()]?\s*(?:as\s+(?:stated|quoted|written|used|defined)\s+in|"
    rf"(?:appears?|is|are|mean(?:s|t)?)\s+in|"
    rf"(?:como\s+)?consta\s+n[oa]|(?:diz|afirma|segundo)\s+[oa]?|from|do|da)\s+"
    rf"(?:the\s+)?(?P<source>{_FILING}|{_RULE})\b"
)
_SOURCE_TAG = re.compile(rf"^\s*\(\s*(?:the\s+)?(?P<source>{_FILING}|{_RULE})\b[^)]*\)")
_RULE_ID = r"[A-Za-z][A-Za-z0-9.]*-[A-Za-z0-9.-]+"
_NAMED_RULE = re.compile(rf"\[({_RULE_ID})\]|\b{_RULE}\.?\s+({_RULE_ID})\b", re.IGNORECASE)
_QUOTE_JOIN = re.compile(r"\s*,?\s*(?:and|or|e|ou)?\s*", re.IGNORECASE)
_CLAIM_DATE = re.compile(
    r"\b(?:as of|on the review date|in force on|dated|vigente em|na data de revisao|datad[ao] de)"
    r"\s*[:(]?\s*(\d{4}-\d{2}-\d{2})\b"
)


def _fold(text):
    return "".join(char for char in unicodedata.normalize("NFD", text.casefold()) if not unicodedata.combining(char))


def _parts(prompt):
    marker = DOCUMENT.search(prompt)
    if marker is None:
        return {}, "", "", {}
    context_header = CONTEXT.search(prompt, 0, marker.start())
    versions = (
        printed_sections(prompt, context_header.end(), marker.start(), regulatory=True) if context_header else {}
    )
    # Keep the pinned matcher input while quote verification retains every version.
    rules = {pid: entries[-1][2] for pid, entries in versions.items()}
    footer = _DATE_FOOTER.search(prompt, marker.end())
    document = prompt[marker.end() : footer.start() if footer else None]
    return rules, document, footer[1] if footer else "", versions


def _roman_number(value):
    if not _ROMAN.fullmatch(value):
        return None
    total, following = 0, 0
    for digit in reversed(value.lower()):
        number = _ROMAN_DIGITS[digit]
        total += number if number >= following else -number
        following = number
    return total


def _item_end(text, markers, index):
    segment = markers[index][1]
    later = markers[index + 1 :]
    if segment.isdigit():
        return next((marker.start() for marker in later if marker[1].isdigit()), len(text))
    if not segment.isalpha():
        return None
    same_case = [
        marker
        for marker in later
        if marker[1].isalpha()
        and marker[1].islower() == segment.islower()
        and (len(marker[1]) == 1 or _ROMAN.fullmatch(marker[1]))
    ]
    if not same_case:
        return len(text)
    first, *rest = same_case
    if len(segment) > 1:
        return first.start() if _ROMAN.fullmatch(segment) else None
    alpha_next = chr(ord(segment) + 1)
    first_roman = _roman_number(first[1])
    if first[1] == alpha_next:
        if first_roman == 1 and rest and _roman_number(rest[0][1]) == 2:
            return None
        return first.start()
    if first_roman is None:
        return first.start()
    roman = _roman_number(segment)
    if roman is not None and first_roman == roman + 1:
        # A one-letter Roman numeral can have a multi-letter sibling, e.g. (i), (ii).
        return first.start()
    # A same-case Roman list may be nested inside a lettered paragraph. The
    # next letter confirms the enclosing boundary, as in (a), (i), (b).
    if first_roman != 1:
        return None
    for expected, marker in enumerate(rest, start=2):
        value = _roman_number(marker[1])
        if marker[1] == alpha_next or value is None:
            return marker.start()
        if value != expected:
            return None
    return len(text) if rest else None


def _rule_text(body, segments):
    body = _HEADING.split(body, maxsplit=1)[0].lstrip()
    while metadata := RULE_METADATA.match(body):
        body = body[metadata.end() :].lstrip()
    text = RULE_METADATA.split(body, maxsplit=1)[0]
    heading = _ARTICLE_HEADING.search(text, text.find("\n") + 1) if "\n" in text else None
    if heading is not None:
        text = text[: heading.start()]
    for segment in segments:
        markers = list(_ITEM.finditer(text))
        matches = [index for index, match in enumerate(markers) if match[1] == segment]
        if len(matches) != 1:
            return None
        index = matches[0]
        stop = _item_end(text, markers, index)
        if stop is None:
            return None
        text = text[markers[index].start() : stop]
    return text


def _rule_texts(pid, versions):
    """Return each candidate version's cited text, or None where its scope is unclear."""
    parent = max((key for key in versions if pid == key or pid.startswith(key + "-")), key=len, default=None)
    if parent is None:
        return ()
    segments = pid[len(parent) + 1 :].split("-") if pid != parent else ()
    candidates = [(body, valid_provision_id(pid, {parent: body})) for _, _, body in versions[parent]]
    if not any(valid for _, valid in candidates):
        return ()
    return tuple(_rule_text(body, segments) if valid else None for body, valid in candidates)


def _source(prefix, suffix):
    prefix, suffix = _fold(prefix), _fold(suffix)
    trailing = _SUFFIX.match(suffix) or _SOURCE_TAG.match(suffix)
    suffix_match = _SOURCE.fullmatch(trailing["source"]) if trailing else None
    subjects = list(_SOURCE.finditer(prefix))
    cues = list(_CUE.finditer(prefix))
    last = cues[-1] if cues else None
    if last and last.lastgroup == "literal":
        preceding = [subject for subject in subjects if subject.start() < last.start()]
        subjects = preceding or subjects
        if suffix_match and subjects:
            suffix_source = suffix_match.lastgroup
            return suffix_source if subjects[-1].lastgroup == suffix_source else None
        if subjects:
            return subjects[-1].lastgroup
    if suffix_match:
        return suffix_match.lastgroup
    if subjects and _ACCORDING.search(prefix):
        return subjects[-1].lastgroup
    if not cues and re.match(r"^\s*(?:in summary|in substance|em resumo|em sintese)\s*,", prefix):
        return "nonliteral"
    if last and last.lastgroup == "nonliteral":
        return "nonliteral"
    if subjects and prefix.rstrip().endswith(":"):
        return subjects[-1].lastgroup
    return None


def _quote_issues(finding, index, document, versions, review_date):
    issues = []

    def record(field, ordinal, quote, status, reason):
        issue = {
            "finding": index,
            "field": field,
            "ordinal": ordinal,
            "quote": quote,
            "status": status,
            "reason": reason,
        }
        issues.append(dict(issue, id=digest(issue)))

    edit = finding["edit"]
    if edit is not None and edit["current_span"] not in document:
        record("current_span", 0, edit["current_span"], "false_attribution", "current_span_absent_from_filing")
    cited = _ids(finding, "provision_ids")
    identifiers = cited | _ids(finding, "document_evidence_ids") | {finding["clause_id"]}
    filing = _normal(document)
    for field in ("explanation", "question"):
        text = finding[field]
        if not text:
            continue
        quotes = list(_QUOTE.finditer(text))
        prior_source, prior_context = None, ""
        for n, match in enumerate(quotes):
            quote = _normal(next(group for group in match.groups() if group is not None))
            if not quote:
                continue
            prefix = text[quotes[n - 1].end() if n else 0 : match.start()]
            suffix = text[match.end() : quotes[n + 1].start() if n + 1 < len(quotes) else len(text)]
            joins_previous = _QUOTE_JOIN.fullmatch(prefix)
            prefix = _CLAUSE_BREAK.split(prefix)[-1]
            suffix = _CLAUSE_BREAK.split(suffix, maxsplit=1)[0]
            source = _source(prefix, suffix)
            context = prefix + " " + suffix
            if source is None and joins_previous:
                source, context = prior_source, prior_context
            prior_source, prior_context = source, context
            if source == "nonliteral" or (source is None and quote in identifiers):
                continue
            if source is None:
                record(field, n, quote, "ambiguous", "unattributed_quote")
            elif source == "filing":
                if quote not in filing:
                    record(field, n, quote, "false_attribution", "quote_absent_from_filing")
            else:
                named = {
                    pid
                    for pid in (cited | versions.keys())
                    if re.search(rf"(?<![\w.-]){re.escape(pid)}(?![\w.-])", context)
                }
                named.update(
                    next(value for value in match.groups() if value) for match in _NAMED_RULE.finditer(context)
                )
                candidates = named or cited
                matching = [bodies for pid in candidates & cited if (bodies := _rule_texts(pid, versions))]
                if named - cited or (candidates and not matching):
                    record(field, n, quote, "false_attribution", "rule_not_cited_or_supplied")
                    continue
                dates = set(_CLAIM_DATE.findall(_fold(context)))
                if (
                    not matching
                    or any(len(bodies) != 1 or bodies[0] is None for bodies in matching)
                    or (dates and dates != {review_date})
                ):
                    record(field, n, quote, "ambiguous", "rule_identity_or_date_unclear")
                elif not any(quote in _normal(body) for (body,) in matching):
                    record(field, n, quote, "false_attribution", "quote_absent_from_cited_rule")
    return issues


def reference_identity(prompt, gold, index):
    """Bind an action variant to one finding of one exact prompt and reference."""
    return digest({"prompt": prompt, "gold": gold, "reference": index})


def validate_quote_decision(prompt, finding, issue, decision):
    """Require an explicit attribution decision and verify any claimed source text."""
    if decision in ("nonliteral", "unsupported", "uncertain"):
        return
    _, document, _, versions = _parts(prompt)
    if decision == "filing" and issue["quote"] in _normal(document):
        return
    if isinstance(decision, str) and decision.startswith("rule:"):
        pid = decision[5:]
        if pid in _ids(finding, "provision_ids"):
            bodies = _rule_texts(pid, versions)
            if bodies and all(body is not None and issue["quote"] in _normal(body) for body in bodies):
                return
    raise ValueError(f"{issue['id']}: quote decision needs a verified source or an explicit disposition")


def _reference_variants(prompt, gold, variants):
    for index, ref in enumerate(gold["findings"]):
        alternates = []
        for action in variants.get(reference_identity(prompt, gold, index), ()):
            if ref["type"] == MISSING:
                alternates.append(dict(ref, question=action, explanation=None))
            else:
                edit = dict(ref["edit"], replacement_span=action)
                alternates.append(dict(ref, edit=edit, explanation=None))
        yield ref, alternates


def _match_variant(pred, alternate, rules, evidence, document, versions):
    if _action(pred) != _action(alternate):
        return 0
    credit = _match(pred, alternate, rules, evidence, document)
    if credit or pred["type"] != MISSING or alternate["type"] != MISSING:
        return credit
    # An approved brief question may name just one content term. Require its
    # complete location and evidence before using exact-action credit.
    provisions = _ids(pred, "provision_ids")
    passages = _ids(pred, "document_evidence_ids")
    if (
        not provisions
        or not passages
        or provisions != _ids(alternate, "provision_ids")
        or passages != _ids(alternate, "document_evidence_ids")
        or any(len(bodies := _rule_texts(pid, versions)) != 1 or bodies[0] is None for pid in provisions)
    ):
        return 0
    return _match_marked(pred, alternate, rules, evidence, document)


def _visible_location(pred, passages):
    """Check document citations against their actual text before comparing unmarked references."""
    clause = normalized_id(pred["clause_id"])
    cited = _ids(pred, "document_evidence_ids")
    if clause not in passages or not cited or not cited <= passages.keys():
        return False
    if not pred["edit"]:
        return True
    # Adjacent cited passages may contain an edit that straddles a marker.
    span = pred["edit"]["current_span"]
    if span in passages[clause] and clause in cited:
        return True
    if clause not in cited:
        return False
    keys = list(passages)
    start = keys.index(clause)
    text = passages[clause]
    for key in keys[start + 1 :]:
        if key not in cited:
            break
        text += passages[key]
        if 0 <= text.find(span) < len(passages[clause]):
            return True
    return False


def task_score(prompt: str, gold: dict, answer: str, *, variants=None, quote_decisions=None, passages=None) -> dict:
    """Return audited fields and quote issues for the opt-in scorer.

    Variants are approved actions by reference identity. Quote decisions map
    ambiguous issue IDs to explicit adjudicated attributions.
    """
    obj = _parse(answer)
    result: dict = {
        "reward": 0.0,
        "L": 0,
        "M": 0,
        "U": 0,
        "valid": obj is not None,
        "correct": False,
        "review_flags": [],
    }
    if obj is None or obj["overall"] != gold["overall"]:
        return result
    result["correct"] = True
    refs, predictions = gold["findings"], obj["findings"]
    if not refs:
        result["reward"] = 1.0
        return result
    quote_decisions = quote_decisions or {}
    rules, document, review_date, versions = _parts(prompt)
    evidence = set(RULE.findall(document))
    for ref in refs:
        evidence.update(_ids(ref, "document_evidence_ids"))
    by_reference = list(_reference_variants(prompt, gold, variants or {}))
    best = {0: (0, 0, 0, 0)}
    for index, pred in enumerate(predictions):
        if passages is not None and not _visible_location(pred, passages):
            continue
        issues = _quote_issues(pred, index, document, versions, review_date)
        blocked = False
        for issue in issues:
            accepted = None
            decision = quote_decisions.get(issue["id"]) if issue["status"] == "ambiguous" else None
            if decision is not None:
                validate_quote_decision(prompt, pred, issue, decision)
                if decision != "uncertain":
                    accepted = decision != "unsupported"
            result["review_flags"].append(dict(issue, decision=accepted))
            blocked |= accepted is not True
        if blocked:
            continue
        previous = best.copy()
        for j, (ref, alternates) in enumerate(by_reference):
            credit = _match(pred, ref, rules, evidence, document)
            for alternate in alternates:
                credit = max(credit, _match_variant(pred, alternate, rules, evidence, document, versions))
            if not credit:
                continue
            bit = 1 << j
            for mask, (total, locations, matches, useful) in previous.items():
                if mask & bit or total + credit <= best.get(mask | bit, (0,))[0]:
                    continue
                best[mask | bit] = (total + credit, locations + 1, matches + (credit >= 3), useful + (credit == 5))
    points, locations, matches, useful = max(best.values(), key=lambda item: item[0])
    result.update(reward=2 * points / (5 * (len(predictions) + len(refs))), L=locations, M=matches, U=useful)
    return result
