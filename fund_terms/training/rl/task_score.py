# SPDX-License-Identifier: Apache-2.0
"""The task reward of one completion: verdict must be right, findings score strict F1."""

import functools
import json
import re
import unicodedata
from decimal import Decimal

import _paths  # noqa: F401
import citations
from fteval.matching import (
    current_span,
    match_findings,
    parse_answer,
    provision_id,
    provisions,
    span_sim,
    tokens,
)

# A malformed answer must lower the reward, never abort a rollout merge.
_MALFORMED = (TypeError, ValueError, AttributeError, KeyError)


def case_gold(case: dict) -> dict:
    """The gold answer of a case; ``messages[1]`` holds it as JSON."""
    return json.loads(case["messages"][1]["content"])


def case_prompt(case: dict) -> str:
    """The reviewer prompt of a case; ``messages[0]`` holds it."""
    return case["messages"][0]["content"]


def _filled(value) -> bool:
    """A string that carries text."""
    return isinstance(value, str) and bool(value.strip())


# Filings render table-cell and line breaks as <br>; a quote that writes the break as a space is the same wording.
_BREAK = re.compile(r"<br\s*/?>", re.IGNORECASE)


@functools.lru_cache(maxsize=64)
def _flat_cached(text: str) -> str:
    return re.sub(r"\s+", " ", _BREAK.sub(" ", unicodedata.normalize("NFKC", text))).strip()


def _flat(text) -> str:
    """``text`` with NFKC applied, ``<br>`` read as a space and every whitespace run collapsed to one space."""
    return _flat_cached(text) if isinstance(text, str) else ""


def _evidence(finding) -> list[str]:
    """The finding's evidence entries that carry text."""
    items = finding.get("document_evidence_ids") if isinstance(finding, dict) else None
    return [item for item in items if _filled(item)] if isinstance(items, list) else []


def _is_text_evidence(item: str) -> bool:
    """An evidence entry that quotes the filing (several words) rather than naming a clause by slug."""
    return len(_flat(item).split()) > 1


def _in_prompt(item: str, flat_prompt: str) -> bool:
    """An evidence quote occurs in the prompt verbatim (whitespace-normalized): no word-overlap branch, so a bag of
    the prompt's words is not a quote."""
    return _flat(item) in flat_prompt


def is_grounded(finding, prompt: str, known_ids=frozenset()) -> bool:
    """Whether a predicted finding points at a clause and backs the claim it makes.

    ``fteval.matching`` at the strict level pairs findings on type, provision and span
    similarity alone, so a finding that names nothing but its type would score. Only a
    grounded finding may match: it cites a clause, lists its evidence (a conflict needs some, and every
    entry that quotes the filing must occur in the prompt verbatim), and for a conflict quotes a span that really
    occurs in the prompt together with a replacement that differs from it, while a gap in the rules asks a
    question. A finding that fails this is still counted as a prediction, so it costs precision, but it
    cannot match. ``known_ids`` are the evidence IDs and clause IDs the case's gold uses (headings such as
    "Capítulo VI" or "REMUNERAÇÃO/Taxa Global"): an entry that equals one is an ID, not a quote. A finding that
    cites a provision ID the prompt does not supply (listed, or an inline sub-item of a listed provision) is not
    grounded either: it cannot match gold and still costs precision.
    """
    if not isinstance(finding, dict):
        return False
    if not _filled(finding.get("clause_id")):
        return False
    if not isinstance(finding.get("document_evidence_ids"), list):
        return False
    if not isinstance(finding.get("provision_ids", []), list):
        return False
    if citations.invalid_provision_ids(finding, prompt):
        return False
    flat_prompt = _flat(prompt)
    if any(
        _is_text_evidence(item)
        and _flat(item).lower() not in known_ids
        and not _in_prompt(item, flat_prompt)
        for item in _evidence(finding)
    ):
        return False
    kind = finding.get("type")
    if kind == "conflict":
        edit = finding.get("edit")
        if not isinstance(edit, dict) or not _evidence(finding):
            return False
        current = edit.get("current_span")
        replacement = edit.get("replacement_span")
        # An empty replacement is a deletion, which real gold edits use; the per-pair checks hold it to the gold's.
        if not (_filled(current) and isinstance(replacement, str)):
            return False
        current, replacement = _flat(current), _flat(replacement)
        return current != replacement and current in flat_prompt
    if kind == "insufficient_information":
        return _filled(finding.get("question"))
    return False


# ------------------------------------------------------------------ per-pair meaning checks

_STOP = frozenset("the and for with that this from which what qual como para pelo pela dos das uma que com por".split())


def _occurrences(text: str, span: str) -> list[tuple[int, int]]:
    """Every ``(start, end)`` of ``span`` in ``text``, both already flattened."""
    found, at = [], text.find(span) if span else -1
    while at != -1:
        found.append((at, at + len(span)))
        at = text.find(span, at + 1)
    return found


@functools.lru_cache(maxsize=16)
def _document_lines(prompt: str) -> frozenset:
    """Each non-empty line of the filing (after the last document marker), flattened."""
    marks = [prompt.rfind(marker) for marker in ("[DOCUMENTO]", "[DOCUMENT]")]
    text = prompt[max(marks) :] if max(marks) >= 0 else prompt
    return frozenset(line for line in map(_flat, text.splitlines()) if line)


def _same_locus(predicted: str, gold: str, flat_prompt: str) -> bool:
    """The two spans sit on the same stretch of the filing. A gold span the prompt does not carry verbatim falls
    back to the token similarity ``fteval.matching`` already demands."""
    gold_at = _occurrences(flat_prompt, gold)
    if not gold_at:
        return True
    return any(ps < ge and gs < pe for ps, pe in _occurrences(flat_prompt, predicted) for gs, ge in gold_at)


# ------------------------------------------------------------------ exact quantity and negation facts

_COMPARATORS = (
    ("ge", ("no fewer than", "not fewer than", "no less than", "not less than", "at least", "no minimum of",
            "greater than or equal to", "at a minimum of", "a minimum of", "minimum of",
            "não inferior a", "nao inferior a", "não menos que", "não menos de", "no mínimo", "no minimo",
            "ao menos", "pelo menos", "igual ou superior a", "mínimo de", "minimo de", "a partir de")),
    ("le", ("no more than", "not more than", "not exceed", "not exceeding", "at most", "up to",
            "less than or equal to", "a maximum of", "maximum of",
            "não superior a", "nao superior a", "não mais que", "não mais de", "não exceder", "nao exceder",
            "no máximo", "no maximo", "até", "igual ou inferior a", "máximo de", "maximo de")),
    ("lt", ("fewer than", "less than", "lower than", "below", "under", "inferior a", "menos de", "menos que",
            "menor que", "menor do que", "abaixo de")),
    ("gt", ("more than", "greater than", "higher than", "above", "over", "in excess of", "exceeds", "exceed",
            "superior a", "mais de", "mais que", "maior que", "maior do que", "acima de")),
)
_COMPARATOR_RE = re.compile(
    "|".join(
        rf"(?P<{name}{index}>(?<!\w){re.escape(phrase)}(?!\w))"
        for name, phrases in _COMPARATORS
        for index, phrase in enumerate(sorted(phrases, key=len, reverse=True))
    )
)
# "50 shares or more": the bound follows the quantity
_TRAILING = re.compile(
    r"(?:\s*[^\W\d_]+){0,3}?\s+(?:(?P<ge>or more|or greater|or higher|and above|and over|ou mais|ou superior)"
    r"|(?P<le>or less|or fewer|or lower|or below|and below|ou menos|ou inferior))(?!\w)"
)
_TRAILING_BOUND = re.compile(
    r"(?<!\w)(?:(?P<ge>or more|or greater|or higher|and above|and over|ou mais|ou superior)"
    r"|(?P<le>or less|or fewer|or lower|or below|and below|ou menos|ou inferior))(?!\w)"
)
_NUMBER = re.compile(
    r"(?<![\w.,])(?P<sign>[-−])?(?P<cur>(?:r|us)?\$\s*)?(?P<num>\d[\d.,]*\d|\d)"
    r"(?P<pct>\s*(?:%|percent(?:age)?(?!\w)|per\s?cent(?!\w)|por\s+cento(?!\w)))?"
)

_UNIT_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
               "nine": 9, "um": 1, "uma": 1, "dois": 2, "duas": 2, "três": 3, "tres": 3, "quatro": 4, "cinco": 5,
               "seis": 6, "sete": 7, "oito": 8, "nove": 9}
_TEEN_WORDS = {"ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
               "seventeen": 17, "eighteen": 18, "nineteen": 19, "dez": 10, "onze": 11, "doze": 12, "treze": 13,
               "catorze": 14, "quatorze": 14, "quinze": 15, "dezesseis": 16, "dezessete": 17, "dezoito": 18,
               "dezenove": 19}
_TENS_WORDS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
               "ninety": 90, "vinte": 20, "trinta": 30, "quarenta": 40, "cinquenta": 50, "sessenta": 60,
               "setenta": 70, "oitenta": 80, "noventa": 90}
_HUNDRED_WORDS = {"cem": 100, "cento": 100, "duzentos": 200, "duzentas": 200, "trezentos": 300, "trezentas": 300,
                  "quatrocentos": 400, "quatrocentas": 400, "quinhentos": 500, "quinhentas": 500, "seiscentos": 600,
                  "seiscentas": 600, "setecentos": 700, "setecentas": 700, "oitocentos": 800, "oitocentas": 800,
                  "novecentos": 900, "novecentas": 900}
_THOUSAND_WORDS = frozenset(("thousand", "mil"))
_MILLION_WORDS = frozenset(("million", "millions", "milhão", "milhao", "milhões", "milhoes"))
_NUMBER_WORDS = frozenset(
    (*_UNIT_WORDS, *_TEEN_WORDS, *_TENS_WORDS, *_HUNDRED_WORDS, *_THOUSAND_WORDS, *_MILLION_WORDS, "hundred")
)
_WORD = re.compile(r"[^\W\d_]+")
_JOIN = re.compile(r"\s+|\s*-\s*|\s+(?:and|e)\s+")
# "one", "um" and "uma" are numbers only before a unit; otherwise they are the pronoun or the article.
_ONE_UNIT = re.compile(
    r"\s*(?:\(\s*1\s*\)\s*)?(?:(?:business|working|calendar|fund)\s+)?"
    r"(?:%|percent|por cento|dollars?|dólares?|reais|real(?!\w)|days?|dias?|months?|mês|meses|years?|anos?|"
    r"weeks?|semanas?|hours?|horas?|shares?|cotas?)(?!\w)"
)


def _extend(state, word):
    """The ``(current, thousands, millions, started)`` state after reading number word ``word``, or ``None`` when the
    word cannot continue the number ("ninety nine" can, "two three" cannot)."""
    cur, thousands, millions, started = state
    tail = cur % 100
    if word in _UNIT_WORDS:
        value = _UNIT_WORDS[word]
        if value == 0:
            return (0, 0, 0, True) if not started else None
        return (cur + value, thousands, millions, True) if tail == 0 or (tail >= 20 and tail % 10 == 0) else None
    if word in _TEEN_WORDS:
        return (cur + _TEEN_WORDS[word], thousands, millions, True) if tail == 0 else None
    if word in _TENS_WORDS:
        return (cur + _TENS_WORDS[word], thousands, millions, True) if tail == 0 else None
    if word in _HUNDRED_WORDS:
        return (_HUNDRED_WORDS[word], thousands, millions, True) if cur == 0 else None
    if word == "hundred":
        return (cur * 100 if cur else 100, thousands, millions, True) if cur < 10 else None
    if word in _THOUSAND_WORDS:
        return (0, (cur or 1) * 1000, millions, True) if thousands == 0 and cur < 1000 else None
    if word in _MILLION_WORDS:
        return (0, thousands, (cur or 1) * 1_000_000, True) if millions == 0 and thousands == 0 and cur < 1000 else None
    return None


def _numberize(text: str) -> str:
    """``text`` (flattened, lowercased) with every run of number words read as one value in digits, so "ninety-nine"
    and "noventa e nove" are 99, "dois mil e vinte e seis" is 2026 and "two three" stays two numbers."""
    words = [m for m in _WORD.finditer(text) if m.group() in _NUMBER_WORDS
             and not (m.group() == "cento" and text[: m.start()].rstrip().endswith("por"))]
    out, last, i = [], 0, 0
    while i < len(words):
        state = _extend((0, 0, 0, False), words[i].group())
        if state is None:
            i += 1
            continue
        end, j = words[i].end(), i + 1
        while j < len(words) and _JOIN.fullmatch(text[end : words[j].start()]):
            more = _extend(state, words[j].group())
            if more is None:
                break
            state, end, j = more, words[j].end(), j + 1
        start, word = words[i].start(), words[i].group()
        value = state[0] + state[1] + state[2]
        if j == i + 1 and word in ("one", "um", "uma") and not _ONE_UNIT.match(text, end):
            i = j
            continue
        out.append((start, end, str(value)))
        i = j
    pieces = []
    for start, end, digits in out:
        pieces.append(text[last:start])
        pieces.append(digits)
        last = end
    pieces.append(text[last:])
    return "".join(pieces)


_PERCENT_TAIL = re.compile(r"%|percent|por\s+cento")
_RESTATED = re.compile(
    r"(?P<first>\d[\d.,]*\s*(?:%|percent|por cento)?)\s*\(\s*(?:(?:r|us)?\$\s*)?(?P<again>\d[\d.,]*)(?P<tail>[^)\d]{0,40})\)"
)


def _unrestate(match) -> str:
    """"10 (dez) anos" states the number twice; keep it once (only when both are the same value). "40 (quarenta por
    cento)" keeps its unit: the percent the parenthesis spells out is the number's."""
    first = re.match(r"\d[\d.,]*", match.group("first")).group()
    if _canonical_number(first) != _canonical_number(match.group("again")):
        return match.group()
    if not _PERCENT_TAIL.search(match.group("first")) and _PERCENT_TAIL.search(match.group("tail")):
        return f"{match.group('first').rstrip()}%"
    return match.group("first")


def _lower_digits(text) -> str:
    """The flattened, lowercased text with number words as digits, and a number restated in parentheses kept once."""
    return _RESTATED.sub(_unrestate, _numberize(_flat(text).lower()))


def _canonical_number(raw: str) -> str:
    """``25,000`` and ``25.000`` are 25000, ``1,5`` is 1.5; the digits only, no float anywhere."""
    raw = raw.strip(".,")
    if "," in raw and "." in raw:
        decimal = "," if raw.rfind(",") > raw.rfind(".") else "."
        raw = raw.replace("," if decimal == "." else ".", "").replace(decimal, ".")
    else:
        for sep in (",", "."):
            if sep in raw:
                parts = raw.split(sep)
                thousands = len(parts) > 2 or (len(parts[-1]) == 3 and len(parts[0]) <= 3 and parts[0] != "0")
                raw = raw.replace(sep, "") if thousands else raw.replace(sep, ".")
    whole, _, fraction = raw.partition(".")
    whole, fraction = whole.lstrip("0") or "0", fraction.rstrip("0")
    return f"{whole}.{fraction}" if fraction else whole


_UNIT_SKIP = frozenset(
    "of a an the de da do das dos em or ou and e to worth consecutive total additional "
    "consecutivos more less fewer greater higher lower mais menos superior inferior".split()
)
# "5 business days" and "5 dias úteis" are not "5 calendar days" / "5 dias corridos": the qualifier is part of the unit.
# An unqualified day count is a calendar one, so "calendar" and "corridos" fold into the bare unit.
_UNIT_MODIFIERS = frozenset(("fund", "fundo", "class", "classe"))  # "99 Fund shares": the unit is the share
_SHARE_WORDS = frozenset(("share", "shares", "cota", "cotas", "quota", "quotas"))
_BUSINESS_WORDS = frozenset(("business", "working", "útil", "úteis", "uteis", "util"))
_CALENDAR_WORDS = frozenset(("calendar", "corrido", "corridos"))
_UNIT_ALIASES = {
    "dollar": "usd", "usd": "usd", "real": "brl", "reais": "brl", "brl": "brl",
    "quota": "share", "cota": "share", "share": "share", "dia": "day", "mês": "month", "mes": "month",
    "meses": "month", "ano": "year", "semana": "week", "hora": "hour",
}


def _unit_of(text: str, end: int) -> str:
    """The unit a quantity ending at ``end`` carries: the first word after it that is not a connective (``""`` when
    none), reduced to its singular and mapped to one name per currency, time span or share. A day count keeps the
    business qualifier ("business" / "working" before the unit, "úteis" after it): ``"business day"``."""
    clause = re.split(r"[,;:()\n]|\.\s|\.$", text[end : end + 48])[0]
    business, unit = False, ""
    words = _WORD.findall(clause)[:5]
    for index, word in enumerate(words):
        if word in _BUSINESS_WORDS:
            business = True
        elif word in _CALENDAR_WORDS or word in _UNIT_SKIP:
            continue
        elif unit or index > 2:
            break
        elif word in _UNIT_MODIFIERS and any(w in _SHARE_WORDS for w in words[index + 1 : index + 3]):
            continue
        else:
            word = _UNIT_ALIASES.get(word, word[:-1] if word.endswith("s") and len(word) > 3 else word)
            unit = _UNIT_ALIASES.get(word, word)
    return f"business {unit}" if business and unit == "day" else unit


_BETWEEN = re.compile(r"[ \t]*(?:[^\W\d_]+[ \t]+){0,2}")


def _comparator_hits(flat: str) -> list[tuple[int, int, str]]:
    """``(start, end, class)`` of each comparator phrase; ``flat`` is lowercased with number words already digits."""
    return [
        (match.start(), match.end(), next(name for name, _ in _COMPARATORS if match.lastgroup.startswith(name)))
        for match in _COMPARATOR_RE.finditer(flat)
    ]


_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3, "april": 4, "apr": 4, "may": 5, "june": 6,
    "jun": 6, "july": 7, "jul": 7, "august": 8, "aug": 8, "september": 9, "sept": 9, "sep": 9, "october": 10,
    "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
    "janeiro": 1, "fevereiro": 2, "março": 3, "marco": 3, "abril": 4, "maio": 5, "junho": 6, "julho": 7,
    "agosto": 8, "setembro": 9, "outubro": 10, "novembro": 11, "dezembro": 12,
}
_MONTHS_PT = _MONTHS | {"fev": 2, "abr": 4, "mai": 5, "ago": 8, "set": 9, "out": 10, "dez": 12}
_ORDINAL_SUFFIX = r"st|nd|rd|th|°"


def _date_pattern(months: dict[str, int]) -> re.Pattern:
    month = "|".join(sorted(map(re.escape, months), key=len, reverse=True))
    return re.compile(
        rf"(?<![\w.,/:-])(?:"
        rf"(?P<iso>(?P<iy>\d{{4}})-(?P<im>\d{{1,2}})-(?P<id>\d{{1,2}}))(?!\d)"
        rf"|(?P<num>(?P<n1>\d{{1,2}})[/.-](?P<n2>\d{{1,2}})[/.-](?P<ny>\d{{4}}))(?!\d)"
        # NFKC turns the Portuguese ordinal marker º into o.
        rf"|(?P<dmy>(?P<dd>\d{{1,2}})(?:{_ORDINAL_SUFFIX}|o)?\s+(?:de\s+|of\s+|the\s+)?(?P<dm>{month})\.?"
        rf"(?:(?:\s*,\s*|\s+)(?:de\s+)?(?P<dy>\d{{4}})(?!\d))?)"
        rf"|(?P<mdy>(?P<mm>{month})\.?\s+(?P<md>\d{{1,2}})(?:{_ORDINAL_SUFFIX})?(?!\d)"
        rf"(?:(?:\s*,\s*|\s+)(?P<my>\d{{4}})(?!\d))?)"
        rf"|(?P<ym>(?P<ymm>{month})\.?\s*,?\s*(?:de\s+|of\s+)?(?P<yy>\d{{4}})(?!\d))"
        rf")(?!\w)"
    )


_DATE = _date_pattern(_MONTHS)
_DATE_PT = _date_pattern(_MONTHS_PT)
_TIME = re.compile(
    r"(?<![\w:.,/-])(?:(?P<h1>\d{1,2})(?::(?P<m1>\d{2})(?::(?P<s1>\d{2}))?)?\s*(?P<ap>[ap])\.?m(?!\w)\.?"
    r"|(?P<h2>\d{1,2}):(?P<m2>\d{2})(?::(?P<s2>\d{2}))?(?![\d:])"
    r"|(?P<h3>\d{1,2})h(?P<m3>\d{2})?(?!\w))"
)


def _date_time_spans(flat: str, language: str) -> list[tuple[int, int, str, str]]:
    """``(start, end, value, "date" | "time")`` of each full date or time of day in ``flat``: month names (English and
    Portuguese, full or abbreviated), ISO and numeric dates (day first in Portuguese, month first in English unless
    the first number cannot be a month) and times with a meridiem, 24-hour or ``16h30``. A date keeps the year it
    states (none = ``----``); a time uses a 24-hour clock with seconds when nonzero."""
    pattern, months = (_DATE_PT, _MONTHS_PT) if language == "pt" else (_DATE, _MONTHS)
    found = []
    for match in pattern.finditer(flat):
        year = month = day = None
        if match.group("iso"):
            year, month, day = match.group("iy"), match.group("im"), match.group("id")
        elif match.group("num"):
            first, second, year = match.group("n1"), match.group("n2"), match.group("ny")
            day, month = (first, second) if language == "pt" or int(first) > 12 else (second, first)
        elif match.group("dmy"):
            year, month, day = match.group("dy"), months[match.group("dm")], match.group("dd")
        elif match.group("mdy"):
            year, month, day = match.group("my"), months[match.group("mm")], match.group("md")
        else:
            year, month, day = match.group("yy"), months[match.group("ymm")], None
        if not 1 <= int(month) <= 12 or (day is not None and not 1 <= int(day) <= 31):
            continue
        value = f"{year or '----'}-{int(month):02d}" + (f"-{int(day):02d}" if day is not None else "")
        found.append((match.start(), match.end(), value, "date"))
    for match in _TIME.finditer(flat):
        hour = int(match.group("h1") or match.group("h2") or match.group("h3"))
        minute = int(match.group("m1") or match.group("m2") or match.group("m3") or 0)
        second = int(match.group("s1") or match.group("s2") or 0)
        if match.group("ap"):
            if not 1 <= hour <= 12:
                continue
            hour = hour % 12 + (12 if match.group("ap") == "p" else 0)
        if hour > 24 or minute > 59 or second > 59 or (hour == 24 and (minute or second)):
            continue
        value = f"{hour:02d}:{minute:02d}"
        if second:
            value += f":{second:02d}"
        found.append((match.start(), match.end(), value, "time"))
    return sorted(found)


_LABEL_BOUND = re.compile(
    r"(?<!\w)(?:(?P<le>máxim[oa]s?|maxim[oa]s?|maximum|max\.)|(?P<ge>mínim[oa]s?|minim[oa]s?|minimum|min\.))(?!\w)"
)


def _label_hits(flat: str, hits) -> list[tuple[int, int, str]]:
    """``(start, end, class)`` of each "maximum"/"máxima"/"minimum"/"mínimo" label that is not part of a comparator
    phrase ("a maximum of", "no máximo") the comparator hits already cover."""
    return [
        (m.start(), m.end(), "le" if m.group("le") else "ge")
        for m in _LABEL_BOUND.finditer(flat)
        if not any(s <= m.start() < e or s < m.end() <= e for s, e, _ in hits)
    ]


def _quantity_facts(flat: str, language: str = "en") -> tuple[set, list[tuple[int, int]]]:
    """``("q", comparator, value, unit)`` of every quantity in ``flat``, and the spans of the comparator phrases that
    bound one. The comparator is the phrase right before the number (or "or more" / "or less" after it), else the
    bound a label ahead of it states ("Margem bruta máxima: 40%" is "up to 40%"; one label binds the first number
    after it); ``"eq"`` when there is none. A full date or a time of day is one fact (unit ``date`` / ``time``) and
    takes the comparator before it ("até 5 de janeiro de 2026"); its digits are no quantities of their own."""
    hits, used, found = _comparator_hits(flat), set(), set()
    labels, labels_used = _label_hits(flat, hits), set()
    items = []
    masked = flat
    for start, end, value, unit in _date_time_spans(flat, language):
        items.append((start, end, value, unit))
        masked = masked[:start] + " " * (end - start) + masked[end:]
    for match in _NUMBER.finditer(masked):
        value = Decimal(_canonical_number(match.group("num")))
        if match.group("sign"):
            value = -value
        if match.group("pct"):
            unit = "percent"
        elif match.group("cur"):
            unit = "brl" if match.group("cur").lower().startswith("r") else "usd"
        else:
            unit = _unit_of(flat, match.end())
        items.append((match.start(), match.end(), value, unit))
    for start, end, value, unit in sorted(items, key=lambda item: item[:2]):
        comparator = "eq"
        for index in range(len(hits) - 1, -1, -1):
            h_start, h_end, name = hits[index]
            if h_end <= start and index not in used and _BETWEEN.fullmatch(flat, h_end, start):
                comparator, _ = name, used.add(index)
                break
        if comparator == "eq":
            trailing = _TRAILING.match(flat, end)
            if trailing:
                comparator = "ge" if trailing.group("ge") else "le"
        if comparator == "eq" and unit not in ("date", "time"):
            for index in range(len(labels) - 1, -1, -1):
                l_start, l_end, name = labels[index]
                gap = flat[l_end:start]
                if l_end <= start and index not in labels_used and len(gap) <= 80 and not re.search(r"\d|[.;]\s", gap):
                    comparator, _ = name, labels_used.add(index)
                    break
        found.add(("q", comparator, value, unit))
    return found, [hits[index][:2] for index in used]


_FILLER = frozenset(
    "be is are been being was were to a an the any shall may must will can should do does ser é são ao o os as um uma de "
    "pode podem deve devem poderá deverá estar".split()
)
# Portuguese linking verbs (ser/estar): "que não sejam relacionadas" negates "relacionadas", not the auxiliary. "for" is
# only one in Portuguese text (English "not for sale"), so these apply to Portuguese only.
_FILLER_PT = frozenset(
    "seja sejam sendo sido era eram fosse fossem for forem foi foram será serão seria seriam esteja estejam está estão "
    "estava estavam esteve estiver estiverem estando estado estaria estariam estará estarão estivesse estivessem".split()
)
_NEGATORS_EN = ("not", "never", "nor", "without", "cannot", "no longer", "no")
_NEGATORS_ANY = ("não", "nao", "nem", "sem", "nunca", "jamais", "nenhum", "nenhuma")


def _negation_facts(flat: str, language: str) -> set:
    """``("n", negator, next content word)`` for each negation. Language-specific: Portuguese ``não/nem/sem/nenhum``
    always; English ``not/never/nor/without/no longer`` always and ``no`` only in English text, where it is a
    determiner (in Portuguese ``no`` is the contraction of ``em o``, as in "no Brasil")."""
    negators = (*_NEGATORS_ANY, *(w for w in _NEGATORS_EN if w != "no" or language == "en"))
    pattern = "|".join(re.escape(w) for w in sorted(negators, key=len, reverse=True))
    filler = _FILLER | _FILLER_PT if language == "pt" else _FILLER
    found = set()
    for match in re.finditer(rf"(?<!\w)({pattern})(?!\w)", flat):
        rest = [w for w in _WORD.findall(flat[match.end() : match.end() + 60]) if w not in filler][:1]
        found.add(("n", "não" if match.group(1) == "nao" else match.group(1), rest[0] if rest else ""))
    return found


_PARTY_WORDS = (
    ("administrator", r"administrators?|administrador(?:es|a|as)?"),
    ("manager", r"managers?|gestor(?:es|a|as)?"),
    ("custodian", r"custodians?|custodiantes?"),
    ("distributor", r"distributors?|distribuidor(?:es|a|as)?"),
    ("adviser", r"advis[eo]rs?|consultor(?:es|a|as)?\s+de\s+investimentos?"),
    ("trustee", r"trustees?|fiduciári[oa]s?|fiduciario"),
    ("board", r"boards?|conselhos?"),
    ("fund", r"funds?|fundos?"),
    ("shareholder", r"shareholders?|stockholders?|cotistas?"),
    ("investor", r"investors?|investidor(?:es|a|as)?"),
    ("sponsor", r"sponsors?|patrocinador(?:es|a|as)?"),
    ("auditor", r"auditors?|auditor(?:es|a|as)?"),
    ("transfer agent", r"transfer\s+agents?|agentes?\s+de\s+transfer[êe]ncia"),
)
_PARTY_RE = re.compile(
    "|".join(rf"(?P<p{index}>(?<!\w)(?:{pattern})(?!\w))" for index, (_, pattern) in enumerate(_PARTY_WORDS)),
    re.IGNORECASE,
)


# "Fund shares" and "cotas do fundo" name the share, not the fund as a party.
_FUND_OF_SHARES = re.compile(
    r"(?<!\w)funds?\s+(?=shares?(?!\w))|(?<!\w)(?:cotas?|quotas?)\s+(?:d[oae]s?\s+)?fundos?(?!\w)",
    re.IGNORECASE,
)


def _party_facts(flat: str, region: tuple[int, int] | None = None) -> set:
    """Canonical party names in the text, or overlapping the given character range."""
    flat = _FUND_OF_SHARES.sub(lambda m: " " * len(m.group()), flat)
    start, end = region if region is not None else (0, len(flat))
    return {
        ("p", _PARTY_WORDS[int(m.lastgroup[1:])][0])
        for m in _PARTY_RE.finditer(flat)
        if m.start() < end and start < m.end()
    }


_PARTY_ARTICLE = r"(?:(?:the|o|a|os|as)\s+)?"
_PARTY_JOIN = r"(?:and|or|e|ou)"
_PARTY_PHRASE = _PARTY_ARTICLE + "(?:" + "|".join(pattern for _, pattern in _PARTY_WORDS) + r")(?!\w)"
_PARTY_LIST = rf"{_PARTY_PHRASE}(?:\s+{_PARTY_JOIN}\s+{_PARTY_PHRASE})*"
_PAYMENT_PARTIES = re.compile(
    rf"(?<!\w)(?:(?P<subject>{_PARTY_LIST})\s+"
    r"(?:(?:shall|must|will|may|can|not|devem?|deverá|deverão|não)\s+)*"
    r"(?:bears?|pays?|paid(?!\s+by\b)|arcar(?:á|ão)?|arcam?|pagam?|pagar(?:á|ão)?)\b"
    r"|(?:(?:borne|paid)\s+by|(?:arcad[oa]s?|pag[oa]s?)\s+p(?:or|el[oa]s?))\s+"
    rf"(?P<agent>{_PARTY_LIST})(?!\s+{_PARTY_JOIN}\b))",
    re.IGNORECASE,
)
_PARTY_LIST_TAIL = re.compile(rf"\b{_PARTY_JOIN}\s+{_PARTY_ARTICLE}$", re.IGNORECASE)


def _payer_facts(text: str) -> set:
    """Parties named by a payment verb with a fully recognized subject or agent."""
    return {
        ("payer", party)
        for match in _PAYMENT_PARTIES.finditer(text)
        if not (match.group("subject") and _PARTY_LIST_TAIL.search(text, 0, match.start()))
        for _, party in _party_facts(match.group(match.lastgroup))
    }


_INLINE_TAG = re.compile(r"</?(?:b|u|i|em|strong|span|a|sup|sub|font|small|big|mark)\b[^>]*>", re.IGNORECASE)
_ANY_TAG = re.compile(r"</?[a-z][^>]*>", re.IGNORECASE)


def _facts(text, language: str = "en") -> frozenset:
    """Every quantity, date, time, negation, party and payer fact of ``text`` (flattened, number words as digits, inline
    markup dropped so "<u>4:00</u> p.m." is a time)."""
    flat = _lower_digits(_ANY_TAG.sub(" ", _INLINE_TAG.sub("", _flat(text))))
    quantities, bounds = _quantity_facts(flat, language)
    outside = flat
    for start, end in sorted(bounds, reverse=True):  # "no fewer than 5" states a bound, not a negation
        outside = outside[:start] + " " + outside[end:]
    return frozenset(quantities | _negation_facts(outside, language) | _party_facts(flat) | _payer_facts(flat))


_BUSINESS_TOKEN = re.compile(r"(?<!\w)(?:working|útil|úteis|uteis|util)(?!\w)")
_CALENDAR_TOKEN = re.compile(r"(?<!\w)(?:calendar|corridos?)(?!\w)")


def _canonical_tokens(text: str) -> list[str]:
    """``tokens`` with every comparator phrase one class token and every number one canonical token, so
    "fewer than" and "less than", or "$25,000" and "25.000", compare equal."""
    flat = _CALENDAR_TOKEN.sub(" ", _BUSINESS_TOKEN.sub("business", _lower_digits(text)))
    for start, end, name in reversed(_comparator_hits(flat)):
        flat = f"{flat[:start]} cmp{name} {flat[end:]}"
    flat = _TRAILING_BOUND.sub(lambda m: " cmpge " if m.group("ge") else " cmple ", flat)
    flat = _NUMBER.sub(lambda m: f" num{_canonical_number(m.group('num'))} ", flat)
    return tokens(flat)


def _language(prompt: str) -> str:
    """The case's language, from the prompt's own section markers (``[DOCUMENTO]`` is the Portuguese prompt)."""
    return "pt" if "[DOCUMENTO]" in prompt and "[DOCUMENT]" not in prompt else "en"


def _delta(current, replacement, language: str):
    """The facts an edit adds and the facts it removes."""
    before, after = _facts(current, language), _facts(replacement, language)
    return after - before, before - after


def _same_facts(pred: frozenset, gold: frozenset) -> bool:
    """The two fact sets are equal. A gold quantity with no comparator ("two percent") is met by that quantity under
    any comparator ("no more than two percent"); a gold bound ("fewer than 99") is met by that bound only."""
    bare = {fact for fact in gold if fact[0] == "q" and fact[1] == "eq"}

    def met(fact) -> bool:
        return fact in gold or (fact[0] == "q" and ("q", "eq", *fact[2:]) in bare)

    return all(met(fact) for fact in pred) and all(
        fact in pred or (fact in bare and any(p[0] == "q" and p[2:] == fact[2:] for p in pred)) for fact in gold
    )


_UNIT_BREAK = re.compile(
    r"\n|</?(?:t[dhr]|table|thead|tbody|tfoot|caption|p|li|ul|ol|div|h[1-6])\b[^>]*>", re.IGNORECASE
)
_SENTENCE_END = re.compile(r"(?<![ap]\.m)[.!?](?=\s)")
_TABLE_ROW = re.compile(r"<(/?)tr\b[^>]*>", re.IGNORECASE)
_CLASS_NUMBER = re.compile(r"\b(class|classe)\s+\d+(?!\w|[.,]\d|%)", re.IGNORECASE)


@functools.lru_cache(maxsize=16)
def _units(prompt: str) -> tuple[str, tuple[tuple[int, int], ...]]:
    """``(flat_prompt, spans)``: the flattened prompt and the ``(start, end)`` of each paragraph or table cell of its
    filing (the text after the last document marker, split at line breaks and HTML block/table tags), in
    ``flat_prompt`` offsets."""
    flat = _flat(prompt)
    marks = [prompt.rfind(marker) for marker in ("[DOCUMENTO]", "[DOCUMENT]")]
    document = prompt[max(marks) :] if max(marks) >= 0 else prompt
    spans, cursor = [], max(flat.rfind(m) for m in ("[DOCUMENTO]", "[DOCUMENT]")) if max(marks) >= 0 else 0
    for piece in _UNIT_BREAK.split(document):
        text = _flat(piece)
        if not text:
            continue
        at = flat.find(text, max(cursor, 0))
        if at >= 0:
            spans.append((at, at + len(text)))
            cursor = at + len(text)
    return flat, tuple(spans)


def _unit_bounds(prompt: str, start: int, end: int) -> tuple[int, int] | None:
    """The paragraph or table cell(s) of the filing that hold ``flat_prompt[start:end]``: ``(left, right)``, or ``None``
    when the stretch is not inside the filing's text."""
    _, spans = _units(prompt)
    left = next((s for s, e in spans if s <= start < e), None)
    right = next((e for s, e in spans if s < end <= e), None)
    return None if left is None or right is None or right < left else (left, right)


def _clause_bounds(prompt: str, start: int, end: int) -> tuple[int, int] | None:
    """The sentence (inside its paragraph or table cell) that encloses ``flat_prompt[start:end]``."""
    flat, _ = _units(prompt)
    bounds = _unit_bounds(prompt, start, end)
    if bounds is None:
        return None
    left, right = bounds
    for match in _SENTENCE_END.finditer(flat, left, start):
        left = match.end()
    after = _SENTENCE_END.search(flat, end, right)
    return left, (after.end() if after else right)


def _row_label(flat: str, left: int) -> str:
    """The preceding cells in the same row, excluding rows with numeric data in those cells."""
    row = None
    for match in _TABLE_ROW.finditer(flat, 0, left):
        row = None if match.group(1) else match.end()
    if row is None:
        return ""
    text = _flat(_ANY_TAG.sub(" ", flat[row:left]))
    text = _CLASS_NUMBER.sub(r"\1", text)
    return f"{text}: " if text and not re.search(r"\d", text) else ""


def _clause_delta(prompt: str, edit: dict, gold_edit: dict, language: str):
    """``((added, removed), (gold_added, gold_removed))`` of the two edits applied to the source clause that encloses
    the gold's current span, so a quantity keeps the comparator, unit and negation the clause around the span gives it
    ("up to 50%": replacing ``50`` by ``40`` and ``50%`` by ``40%`` is the same edit). ``None`` when either span cannot
    be placed in one paragraph or cell of the filing (the facts of the spans themselves are compared then)."""
    flat = _flat(prompt)
    gold_at = _occurrences(flat, gold_edit["current_span"])
    placed = None
    for ps, pe in _occurrences(flat, edit["current_span"]):
        placed = next(((gs, ge, ps, pe) for gs, ge in gold_at if ps < ge and gs < pe), None)
        if placed:
            break
    if not placed:
        return None
    gs, ge, ps, pe = placed
    gold_clause, clause = _clause_bounds(prompt, gs, ge), _clause_bounds(prompt, ps, pe)
    if gold_clause is None or clause is None:
        return None
    left, right = min(gold_clause[0], clause[0]), max(gold_clause[1], clause[1])
    if _unit_bounds(prompt, left, right) is None:
        return None
    base = flat[left:right]

    label = _row_label(flat, left)
    edited_start, edited_end = min(gs, ps) - left, max(ge, pe) - left

    def clause_facts(text, affected_end):
        # A party elsewhere in the sentence cannot stand in for the party named by the edit.
        parties = _party_facts(text, (edited_start, affected_end))
        return _facts(label + text, language) | {(*party, "edit") for party in parties}

    before = clause_facts(base, edited_end)
    results = []
    for (start, end), text in (((ps, pe), edit["replacement_span"]), ((gs, ge), gold_edit["replacement_span"])):
        after = clause_facts(base[: start - left] + text + base[end - left :], edited_end + len(text) - (end - start))
        results.append((after - before, before - after))
    return results[0], results[1]


def _edit_facts_ok(edit: dict, gold_edit: dict, language: str = "en", prompt: str = "") -> bool:
    """The edit adds and removes the same facts as the gold edit, read on the source clause around the spans (applied
    to it, so the words around a span give a bare value its comparator, unit and negation); a fact the gold edit keeps
    (a 2026 deadline in the line it edits) is not added or removed by it, so a prediction that changes it adds a fact
    the gold does not. The facts of the spans alone when the spans cannot be placed in the filing."""
    placed = _clause_delta(prompt, edit, gold_edit, language) if prompt else None
    if placed is None:
        placed = (
            _delta(edit["current_span"], edit["replacement_span"], language),
            _delta(gold_edit["current_span"], gold_edit["replacement_span"], language),
        )
    (added, removed), (gold_added, gold_removed) = placed
    return _same_facts(added, gold_added) and _same_facts(removed, gold_removed)


def _new_tokens(before: str, after: str) -> tuple[set[str], set[str]]:
    """The tokens an edit adds and the ones it removes."""
    old, new = set(_canonical_tokens(before)), set(_canonical_tokens(after))
    return new - old, old - new


def _moves_like_gold(edit: dict, gold_edit: dict) -> bool:
    """The edit adds most of what the gold edit adds and removes some of what it removes, so an opposite or
    worsening replacement does not pass while other wording of the same fix does."""
    added, removed = _new_tokens(edit["current_span"], edit["replacement_span"])
    gold_added, gold_removed = _new_tokens(gold_edit["current_span"], gold_edit["replacement_span"])
    if gold_added and len(added & gold_added) < 0.6 * len(gold_added):
        return False
    if not gold_added and added:
        return False  # the gold only takes wording out
    return not (gold_removed and not added & gold_added and not removed & gold_removed)


def _conflict_pair_ok(pred: dict, gold: dict, flat_prompt: str, prompt: str) -> bool:
    edit, gold_edit = pred["edit"], gold.get("edit")
    if not isinstance(gold_edit, dict):
        return True
    current, replacement = _flat(edit["current_span"]), _flat(edit["replacement_span"])
    gold_current = _flat(gold_edit.get("current_span"))
    if gold_current and not _same_locus(current, gold_current, flat_prompt):
        return False
    if gold_current and gold_current.lower() in replacement.lower() and gold_current.lower() not in current.lower():
        return False  # reintroduces the span the gold edit removes
    gold_replacement = _flat(gold_edit.get("replacement_span"))
    if (
        len(replacement) >= 12
        and replacement != gold_replacement
        and any(line == replacement and current not in line for line in _document_lines(prompt))
    ):
        return False  # the replacement is the current text of another clause (the gold's own wording may be)
    mine = {"current_span": current, "replacement_span": replacement}
    theirs = {"current_span": gold_current, "replacement_span": gold_replacement}
    if not _moves_like_gold(mine, theirs) or not _edit_facts_ok(mine, theirs, _language(prompt), prompt):
        return False
    return _evidence_ok(pred, gold, gold_current, flat_prompt, prompt)


EVIDENCE_MIN_CHARS = 40
_CASE_ID = re.compile(r"^\[([^\]\s]{1,60})\]", re.MULTILINE)


def _locus_windows(gold: dict, gold_current: str, flat_prompt: str, prompt: str = "") -> list[tuple[int, int]]:
    """Where the gold edit sits in the filing: the sentence around each occurrence of its current span, cut at the
    paragraph or table cell it lies in (``_clause_bounds``: a sentence search never runs over a line break or a table
    row or cell), and each place a text evidence entry of the gold occurs. A span outside the filing's own text (the
    regulatory context) keeps only its own extent. Empty when the filing carries neither (an unresolved locus)."""
    windows = []
    for start, end in _occurrences(flat_prompt, gold_current):
        windows.append(_clause_bounds(prompt, start, end) or (start, end))
    for item in _evidence(gold):
        if _is_text_evidence(item):
            windows.extend(_occurrences(flat_prompt, _flat(item)))
    return windows


def _case_ids(prompt: str, windows: list[tuple[int, int]], flat_prompt: str) -> set[str]:
    """The filing's own clause IDs (``[c-1]`` at the start of a document line) whose line overlaps the gold locus; every
    one of them when the locus is unresolved (IDs are all that can then be accepted)."""
    marks = [prompt.rfind(marker) for marker in ("[DOCUMENTO]", "[DOCUMENT]")]
    document = prompt[max(marks) :] if max(marks) >= 0 else prompt
    ids = set()
    for line in document.splitlines():
        found = _CASE_ID.match(line)
        if not found:
            continue
        if not windows:
            ids.add(found.group(1).lower())
            continue
        text = _flat(line)
        if any(ps < we and ws < pe for ps, pe in _occurrences(flat_prompt, text) for ws, we in windows):
            ids.add(found.group(1).lower())
    return ids


def _evidence_ok(pred: dict, gold: dict, gold_current: str, flat_prompt: str, prompt: str = "") -> bool:
    """At least one evidence entry is recognized, and only by an exact rule: an ID of the gold (its evidence slugs and
    clause ID) or of the filing's own clause at the gold locus, or a passage that occurs verbatim in the filing
    (whitespace-normalized), has at least ``EVIDENCE_MIN_CHARS`` characters and overlaps the gold locus. There is no
    similarity branch; when the gold locus cannot be resolved in the filing only IDs are accepted."""
    slugs = {_flat(item).lower() for item in _evidence(gold)}
    slugs.add(_flat(gold.get("clause_id")).lower())
    slugs.discard("")
    windows = _locus_windows(gold, gold_current, flat_prompt, prompt)
    slugs |= _case_ids(prompt, windows, flat_prompt)
    for item in _evidence(pred):
        text = _flat(item)
        if text.lower() in slugs:
            return True
        if not windows or not _is_text_evidence(item) or len(text) < EVIDENCE_MIN_CHARS:
            continue
        if any(ps < we and ws < pe for ps, pe in _occurrences(flat_prompt, text) for ws, we in windows):
            return True
    return False


_QUESTION_STOP = frozenset(
    # English
    "the and for with that this from which what when where whether who whom whose does did have has had been being "
    "were was are will would should could shall must may might can any each every some such than then there these "
    "those their they them into onto upon about also only other more most less please clarify confirm specify state "
    "describe explain provide kind regarding concerning under over between within without after before during "
    # Portuguese
    "qual quais quem quando onde como porque porquê para pelo pela pelos pelas dos das uma uns umas que com por sem "
    "sob sobre entre ate até esta este estas estes essa esse essas esses isso isto aquele aquela mais menos muito "
    "foram sido sendo serao serão pode podem deve devem deveria tambem também apenas outro outra outros outras "
    "favor esclarecer esclareça informar informe indicar indique confirmar confirme".split()
)


def _stem(word: str) -> str:
    """A light stem so "deducted", "deduction" and "deducting", or "cotas" and "cota", compare equal."""
    word = "".join(c for c in unicodedata.normalize("NFD", word) if not unicodedata.combining(c))
    for suffix in ("ations", "ation", "coes", "cao", "ings", "ing", "ions", "ion", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def _content(text) -> set[str]:
    """The content terms of a question: words of at least 4 letters, stopwords (English and Portuguese) removed, stemmed."""
    return {_stem(word) for word in tokens(text) if len(word) >= 4 and word not in _QUESTION_STOP and word not in _STOP}


QUESTION_MIN_SHARE = 0.5


def _question_pair_ok(pred: dict, gold: dict) -> bool:
    """The question asks for the gold's missing item: it contains at least half of the gold question's content terms
    (stopwords and provision IDs removed). Naming a provision does not count."""
    question = _flat(pred.get("question")).lower()
    gold_question = gold.get("question")
    if not _filled(gold_question):
        return True
    names = {name for item in (*provisions(gold), *provisions(pred)) for name in (provision_id(item).lower(),)}
    names |= {_stem(part) for name in names for part in tokens(name)}
    ours, theirs = _content(question) - names, _content(gold_question) - names
    if not theirs:
        return question == _flat(gold_question).lower()
    return len(ours & theirs) >= QUESTION_MIN_SHARE * len(theirs)


def _pair_ok(pred: dict, gold: dict, flat_prompt: str, prompt: str) -> bool:
    if pred.get("type") == "conflict":
        return _conflict_pair_ok(pred, gold, flat_prompt, prompt)
    return _question_pair_ok(pred, gold)


def _assign(grounded: list[dict], gold_findings: list, prompt: str) -> int:
    """Matches under the strict level of ``fteval.matching`` AND the per-pair meaning checks, assigned best-first
    as fteval does, so a pair that fails a check never takes the slot of one that passes."""
    flat_prompt = _flat(prompt)
    pairs = []
    for gi, gold in enumerate(gold_findings):
        if not isinstance(gold, dict):
            continue
        for pi, pred in enumerate(grounded):
            if not match_findings([pred], [gold], prompt)["strict"] or not _pair_ok(pred, gold, flat_prompt, prompt):
                continue
            sim = span_sim(current_span(pred), current_span(gold)) if gold.get("type") == "conflict" else 0.0
            pairs.append((-sim, -len(provisions(pred) & provisions(gold)), gi, pi))
    pairs.sort()
    used_gold, used_pred, matched = set(), set(), 0
    for _, _, gi, pi in pairs:
        if gi not in used_gold and pi not in used_pred:
            used_gold.add(gi)
            used_pred.add(pi)
            matched += 1
    return matched


def _known_ids(gold_findings: list):
    """Every clause ID and evidence entry the gold findings use, flattened and lowercased."""
    for gold in gold_findings:
        if isinstance(gold, dict):
            yield _flat(gold.get("clause_id")).lower()
            for item in _evidence(gold):
                yield _flat(item).lower()


def task_score(raw: str, gold: dict, prompt: str) -> float:
    """0 when the answer is unparseable or its overall verdict is wrong; otherwise the strict
    finding F1 over the grounded predictions, 1.0 when either both sides list no finding or
    they match exactly. A pair matches when it passes ``fteval.matching`` at the strict level and
    points at the same stretch of the filing with an action of the right kind (see ``_assign``)."""
    try:
        overall, findings, invalid = parse_answer(raw)
    except _MALFORMED:
        return 0.0
    if not isinstance(gold, dict) or overall is None or overall != gold.get("overall"):
        return 0.0
    gold_findings = gold.get("findings")
    if not isinstance(gold_findings, list):
        gold_findings = []
    predicted = len(findings) + invalid
    if predicted == 0 and not gold_findings:
        return 1.0
    total = predicted + len(gold_findings)
    if total == 0:
        return 1.0
    prompt = prompt if isinstance(prompt, str) else ""
    known = frozenset(_known_ids(gold_findings))
    grounded = [f for f in findings if is_grounded(f, prompt, known)]
    try:
        matched = _assign(grounded, gold_findings, prompt)
    except _MALFORMED:
        return 0.0
    return 2.0 * matched / total


def task_score_safe(raw: str, gold: dict, prompt: str) -> tuple[float, bool]:
    """``(task_score, failed)``: an exception while scoring one completion scores that completion 0 and is reported,
    so one pathological answer cannot abort a rollout merge."""
    try:
        return task_score(raw, gold, prompt), False
    except Exception:  # noqa: BLE001 - scoring must never abort a merge; the caller counts the failure
        return 0.0, True


def score_case_completions(raws: list[str], case: dict) -> list[float]:
    """``task_score`` of every completion of one case; a malformed answer or case scores 0."""
    try:
        gold, prompt = case_gold(case), case_prompt(case)
    except _MALFORMED:
        return [0.0 for _ in raws]
    return [task_score_safe(raw, gold, prompt)[0] for raw in raws]
