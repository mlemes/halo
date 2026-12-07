"""Split CVM 175 and SEC Rule 23c-3 texts into provisions with stable IDs.

Run:  python3 -m casegen.rules
Writes out/rules/<ruleset_id>.md, out/rules/provisions.jsonl and
out/rules/RULESET_NOTES.md.

ID scheme
---------
CVM 175, Parte Geral:      cvm175-pg-art5-par7-inc2-ale-a
Anexo Normativo I..V:      cvm175-a1-art2-par1-inc13-ale-e  (a2 = FIDC, a3 = FII,
                           a4 = FIP, a5 = ETF; a1 = FIF, shared by the four FIF
                           categories)
SEC Rule 23c-3:            sec-23c-3-b-4-i-A

Paragraph ``par-unico`` is the "Parágrafo único"; a paragraph suffixed with a
letter keeps the suffix (``par3-A``).  Incisos keep their Roman numeral and
alíneas their letter.

The CVM consolidated PDFs print each amendment variant inline: the old text,
then the new text, then a note such as "Alínea "e" com redação dada pela
Resolução CVM nº 240".  The parser records those spans so the FIDC wording of
2026-03-04, 2026-03-05 and 2026-11-01 can be produced from the same source.
"""

from __future__ import annotations

import collections
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

from . import common

# --------------------------------------------------------------------------
# Line patterns (CVM texts, pdftotext output)
# --------------------------------------------------------------------------
ART_RE = re.compile(r"^Art\.\s*(\d+)(?:-([A-Z]))?\s*(?:º|\.)?\s*(.*)$")
PAR_RE = re.compile(r"^§\s*(\d+)(?:-([A-Z]))?\s*(?:º|\.)?\s*(.*)$")
PARU_RE = re.compile(r"^Parágrafo único\s*[.:–-]?\s*(.*)$")
INC_RE = re.compile(r"^([IVXLCDM]+)\s*[–-]\s+(.*)$")
ALE_RE = re.compile(r"^([a-z])\)\s*(.*)$")
HEAD_RE = re.compile(r"^(CAPÍTULO|Seção|Subseção)\s+[IVXLCDM0-9]+\s*[–-]\s+(.*)$")

ANN_RE = re.compile(
    r"^(?P<label>.{0,90}?)\s*"
    r"(?P<how>com redação dada|incluíd[oa]|revogad[oa]|renumerad[oa]|alterad[oa])"
    r"\s+pela\s+Resolução CVM nº\s*(?P<num>\d+)",
    re.IGNORECASE,
)

FURNITURE = [
    re.compile(r"^COMISSÃO DE VALORES MOBILIÁRIOS$"),
    re.compile(r"^Rua Sete de Setembro, 111"),
    re.compile(r"^Rua Cincinato Braga, 340"),
    re.compile(r"^SCN Q\.02"),
    re.compile(r"^www\.cvm\.gov\.br$"),
    re.compile(r"^RESOLUÇÃO CVM Nº 175, DE 23 DE DEZEMBRO DE 2022\.$"),
    re.compile(r"^ANEXO NORMATIVO [IVX]+ DA RESOLUÇÃO CVM Nº 175.*$"),
    re.compile(r"^\d{1,3}$"),
]

TERMINAL = tuple(".:;!?”\"")

#: Parte Geral sections dropped from every rules set, with the reason.
PG_DROPS = [
    (
        "CAPÍTULO III – CARACTERÍSTICAS, CONSTITUIÇÃO E COMUNICAÇÃO",
        "Seção II – Constituição e Registro",
        "CVM registration and supervision procedure (arts. 7-11: registro de "
        "funcionamento, cancelamento, prazos da Superintendência). Not a term "
        "of the regulamento.",
    ),
    (
        "CAPÍTULO III – CARACTERÍSTICAS, CONSTITUIÇÃO E COMUNICAÇÃO",
        "Seção III – Comunicação",
        "Electronic-communication mechanics between CVM, cotistas and "
        "administrador (arts. 12-13). Procedural, not a regulamento term.",
    ),
    (
        "CAPÍTULO XV – MANUTENÇÃO DE ARQUIVOS",
        None,
        "Record-keeping duty towards the CVM (art. 130): supervision "
        "procedure.",
    ),
    (
        "CAPÍTULO XVI – PENALIDADES E MULTA COMINATÓRIA",
        None,
        "Sanctions and daily fines (arts. 131-132).",
    ),
    (
        "CAPÍTULO XVII – DISPOSIÇÕES FINAIS E TRANSITÓRIAS",
        None,
        "Final and transitional provisions (arts. 133-141: adaptation "
        "deadlines, revocations, entry into force).",
    ),
]

SOURCE_FILES = {
    "pg": ("ParteGeral.txt", "cvm175-pg"),
    "a1": ("Anexo01.txt", "cvm175-a1"),
    "a2": ("Anexo02.txt", "cvm175-a2"),
    "a3": ("Anexo03.txt", "cvm175-a3"),
    "a4": ("Anexo04.txt", "cvm175-a4"),
    "a5": ("Anexo05.txt", "cvm175-a5"),
}

RULESET_WINDOW = {
    "cvm175-fif@2026-03-04": ("2026-03-04", "2026-03-04", "Res. CVM 175/2022, alterações até 214/24"),
    "cvm175-fidc@2026-03-04": ("2026-03-04", "2026-03-04", "Res. CVM 175/2022, alterações até 214/24"),
    "cvm175-fidc@2026-03-05": ("2026-03-05", "2026-10-31", "Res. CVM 175/2022 + 240/26"),
    "cvm175-fidc@2026-11-01": ("2026-11-01", "2026-11-01", "Res. CVM 175/2022 + 240/26 + 247/26"),
    "cvm175-fii@2026-03-04": ("2026-03-04", "2026-03-04", "Res. CVM 175/2022, alterações até 214/24"),
    "cvm175-fip@2026-03-04": ("2026-03-04", "2026-03-04", "Res. CVM 175/2022, alterações até 214/24"),
    "cvm175-etf@2026-03-04": ("2026-03-04", "2026-03-04", "Res. CVM 175/2022, alterações até 214/24"),
    common.US_RULESET: ("2021-08-01", "2021-08-01", "eCFR 17 CFR 270.23c-3, version 2021-08-01"),
}


ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}


def roman_to_int(value: str) -> int:
    total = 0
    previous = 0
    for char in reversed(value):
        current = ROMAN[char]
        if current < previous:
            total -= current
        else:
            total += current
            previous = current
    return total


def _clean_lines(text: str) -> list[str]:
    lines = []
    for raw in text.splitlines():
        stripped = raw.replace("\f", " ").strip()
        if not stripped:
            continue
        if any(pattern.match(stripped) for pattern in FURNITURE):
            continue
        lines.append(stripped)
    return lines


def _strip_label(text: str) -> str:
    text = re.sub(
        r"^(?:Art\.\s*\d+(?:-[A-Z])?\s*[º.]?|§\s*\d+(?:-[A-Z])?\s*[º.]?|"
        r"Parágrafo único\s*[.:]?|[IVXLCDM]+\s*[–-]|[a-z]\))\s*",
        "",
        text,
    )
    return common.normalize_ws(text)


def _pg_body(lines: list[str]) -> list[str]:
    """Drop the summary/table of contents of the consolidated Parte Geral."""
    for index, line in enumerate(lines):
        if line == "CAPÍTULO I – ÂMBITO E FINALIDADE":
            return lines[index:]
    return lines


def parse_cvm(text: str, prefix: str, doc: str) -> list[dict]:
    """Parse one CVM text into provision blocks (plus headings and notes)."""
    lines = _clean_lines(text)
    if doc == "pg":
        lines = _pg_body(lines)

    blocks: list[dict] = []
    current = None
    art = par = inc = None
    chapter = section = ""
    for line in lines:
        ann = ANN_RE.match(line)
        if ann:
            blocks.append(
                {
                    "kind": "ann",
                    "text": line,
                    "label": ann.group("label").strip(),
                    "how": ann.group("how").lower(),
                    "num": ann.group("num"),
                    "doc": doc,
                }
            )
            continue

        head = HEAD_RE.match(line)
        if head:
            if head.group(1) == "CAPÍTULO":
                chapter = line
                section = ""
            else:
                section = line
            blocks.append(
                {"kind": "head", "text": line, "level": head.group(1), "id": None, "doc": doc}
            )
            current = None
            continue

        match = ART_RE.match(line)
        if match:
            art = match.group(1) + (f"-{match.group(2)}" if match.group(2) else "")
            par = inc = None
            current = {
                "kind": "art",
                "id": f"{prefix}-art{art}",
                "text": line,
                "doc": doc,
                "chapter": chapter,
                "section": section,
                "art": art,
            }
            blocks.append(current)
            continue

        match = PARU_RE.match(line)
        if match and art:
            if current and not current["text"].rstrip().endswith(TERMINAL):
                current["text"] += " " + line
                continue
            par, inc = "unico", None
            current = {
                "kind": "par",
                "id": f"{prefix}-art{art}-par-unico",
                "text": line,
                "doc": doc,
                "chapter": chapter,
                "section": section,
                "art": art,
                "par": par,
            }
            blocks.append(current)
            continue

        match = PAR_RE.match(line)
        if match and art:
            if current and not current["text"].rstrip().endswith(TERMINAL):
                current["text"] += " " + line
                continue
            par = match.group(1) + (f"-{match.group(2)}" if match.group(2) else "")
            inc = None
            current = {
                "kind": "par",
                "id": f"{prefix}-art{art}-par{par}",
                "text": line,
                "doc": doc,
                "chapter": chapter,
                "section": section,
                "art": art,
                "par": par,
            }
            blocks.append(current)
            continue

        match = INC_RE.match(line)
        if match and art:
            inc = str(roman_to_int(match.group(1)))
            base = f"{prefix}-art{art}"
            if par == "unico":
                base += "-par-unico"
            elif par:
                base += f"-par{par}"
            current = {
                "kind": "inc",
                "id": f"{base}-inc{inc}",
                "text": line,
                "doc": doc,
                "chapter": chapter,
                "section": section,
                "art": art,
                "par": par,
                "inc": inc,
            }
            blocks.append(current)
            continue

        match = ALE_RE.match(line)
        if match and art:
            base = f"{prefix}-art{art}"
            if par == "unico":
                base += "-par-unico"
            elif par:
                base += f"-par{par}"
            if inc:
                base += f"-inc{inc}"
            current = {
                "kind": "ale",
                "id": f"{base}-ale-{match.group(1)}",
                "text": line,
                "doc": doc,
                "chapter": chapter,
                "section": section,
                "art": art,
                "par": par,
                "inc": inc,
            }
            blocks.append(current)
            continue

        if current is not None:
            current["text"] += " " + line
        else:
            blocks.append({"kind": "preamble", "text": line, "id": None, "doc": doc})
    return blocks


# --------------------------------------------------------------------------
# Amendment spans
# --------------------------------------------------------------------------
def annotate_spans(blocks: list[dict]) -> list[str]:
    """Attach each inline amendment note to the variant it describes.

    The consolidated PDFs print the superseded wording first and the current
    wording second, immediately followed by the note.  Everything between the
    second occurrence of an ID and the note (including children such as the
    incisos of a rewritten "Parágrafo único") belongs to the new variant.
    """
    warnings = []
    first_seen: dict[str, int] = {}
    open_start = None
    for index, block in enumerate(blocks):
        if block["kind"] == "ann":
            if open_start is not None:
                targets = list(range(open_start, index))
            else:
                previous = index - 1
                while previous >= 0 and blocks[previous]["kind"] not in ("art", "par", "inc", "ale"):
                    previous -= 1
                targets = [previous] if previous >= 0 else []
            for target in targets:
                blocks[target]["amend"] = block["num"]
                blocks[target]["amend_kind"] = block["how"]
            block["targets"] = targets
            if not targets:
                warnings.append(f"amendment note without target: {block['text']}")
            open_start = None
            continue

        pid = block.get("id")
        if pid:
            if pid in first_seen:
                open_start = index
            else:
                first_seen[pid] = index
    if open_start is not None:
        warnings.append("unterminated amendment span at end of document")

    # "renumerado" notes: the same text reappears under a new number; drop the
    # old-numbered copy.
    for block in blocks:
        if block["kind"] == "ann" and block["how"].startswith("renumerad"):
            for target in block.get("targets", []):
                new = blocks[target]
                key = _strip_label(new["text"])
                for other in blocks:
                    if other is new or other.get("id") is None:
                        continue
                    if other["kind"] in ("art", "par", "inc", "ale") and _strip_label(other["text"]) == key:
                        other["drop_always"] = True
                        break
    return warnings


def _is_revoked(block: dict) -> bool:
    return _strip_label(block["text"]).upper().startswith("REVOGADO") or block["text"].strip().endswith("REVOGADO")


def select_blocks(blocks: list[dict], excluded: set[str]) -> list[dict]:
    """Pick one variant per provision ID, excluding given amendment numbers."""
    groups: dict[str, list[dict]] = collections.OrderedDict()
    first_index: dict[str, int] = {}
    for index, block in enumerate(blocks):
        pid = block.get("id")
        if not pid:
            continue
        groups.setdefault(pid, []).append(block)
        first_index.setdefault(pid, index)

    chosen = []
    for pid, variants in groups.items():
        if any(variant.get("drop_always") for variant in variants):
            continue
        last = variants[-1]
        if _is_revoked(last) and last.get("amend") not in excluded:
            continue
        candidates = [
            variant
            for variant in variants
            if variant.get("amend") not in excluded and not _is_revoked(variant)
        ]
        if not candidates:
            continue
        block = candidates[-1]
        block = dict(block)
        block["_order"] = first_index[pid]
        chosen.append(block)
    chosen.sort(key=lambda item: item["_order"])
    return chosen


def _dropped_pg(block: dict) -> str | None:
    chapter = block.get("chapter", "")
    section = block.get("section", "")
    for drop_chapter, drop_section, reason in PG_DROPS:
        if chapter.startswith(drop_chapter):
            if drop_section is None or section.startswith(drop_section):
                return reason
    return None


def build_cvm_ruleset(doc_keys: list[str], excluded: set[str], ruleset_id: str) -> tuple[str, list[dict], dict]:
    """Assemble a ruleset from a list of source docs (pg, a1..a5)."""
    all_chosen = []
    dropped = []
    warnings = []
    for doc in doc_keys:
        filename, prefix = SOURCE_FILES[doc]
        path = common.inputs_dir() / "rules" / filename
        blocks = parse_cvm(path.read_text(encoding="utf-8"), prefix, doc)
        warnings.extend(f"{filename}: {w}" for w in annotate_spans(blocks))
        chosen = select_blocks(blocks, excluded)
        if doc == "pg":
            kept = []
            for block in chosen:
                reason = _dropped_pg(block)
                if reason:
                    dropped.append(
                        {
                            "provision_id": block["id"],
                            "chapter": block.get("chapter", ""),
                            "section": block.get("section", ""),
                            "reason": reason,
                        }
                    )
                else:
                    kept.append(block)
            chosen = kept
        all_chosen.extend(chosen)

    lines = [f"# Ruleset {ruleset_id}", ""]
    start, end, version = RULESET_WINDOW[ruleset_id]
    lines.append(f"[redação aplicável à data de revisão | versão: {version}]")
    lines.append("")
    provisions = []
    chapter = section = None
    for block in all_chosen:
        if block["doc"] == "pg":
            if block.get("chapter") and block["chapter"] != chapter:
                chapter = block["chapter"]
                section = None
                lines.append(f"## {chapter}")
                lines.append("")
            if block.get("section") and block["section"] != section:
                section = block["section"]
                lines.append(f"### {section}")
                lines.append("")
        text = common.normalize_ws(block["text"])
        lines.append(f"[{block['id']}] {text}")
        lines.append("")
        amend = block.get("amend")
        provisions.append(
            {
                "provision_id": block["id"],
                "ruleset_id": ruleset_id,
                "doc": SOURCE_FILES[block["doc"]][0],
                "kind": block["kind"],
                "chapter": block.get("chapter", ""),
                "section": block.get("section", ""),
                "article": block.get("art"),
                "text": text,
                "amended_by": f"Res. CVM {amend}/26" if amend in ("240", "247") else (f"Res. CVM {amend}" if amend else None),
                "chars": len(text),
            }
        )
    return "\n".join(lines).rstrip() + "\n", provisions, {"dropped": dropped, "warnings": warnings}


# --------------------------------------------------------------------------
# SEC Rule 23c-3 (XML is cleaner and lossless)
# --------------------------------------------------------------------------
def _label_level(label: str) -> str:
    if label.isdigit():
        return "n"
    if label.isupper():
        return "u"
    if len(label) > 1 or label in "ivx":
        return "r"
    return "l"


def parse_sec(path: Path) -> tuple[list[dict], list[str]]:
    tree = ET.parse(path)
    root = tree.getroot()
    warnings = []
    blocks: list[dict] = []
    head = root.find("HEAD")
    if head is not None:
        blocks.append(
            {"kind": "head", "level": "section", "id": None, "text": common.normalize_ws("".join(head.itertext())), "doc": "sec"}
        )
    stack: list[tuple[str, str]] = []
    current = None
    for paragraph in root.iter("P"):
        text = common.normalize_ws("".join(paragraph.itertext()))
        if not text:
            continue
        if text.startswith("["):
            # Federal Register source note at the end of the section.
            continue
        labels = []
        rest = text
        while True:
            match = re.match(r"^\(([A-Za-z0-9]{1,4})\)", rest)
            if not match:
                break
            labels.append(match.group(1))
            rest = rest[match.end():].lstrip()
        if labels:
            for label in labels:
                level = _label_level(label)
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, label))
            pid = "sec-23c-3" + "".join(f"-{label}" for _, label in stack)
            current = {"kind": "p", "id": pid, "text": text, "doc": "sec", "chapter": "", "section": ""}
            blocks.append(current)
        elif current is not None:
            current["text"] += " " + text
        else:
            warnings.append(f"unlabelled paragraph: {text[:60]}")
    return blocks, warnings


def build_sec_ruleset(ruleset_id: str) -> tuple[str, list[dict], dict]:
    blocks, warnings = parse_sec(common.inputs_dir() / "rules" / "sec-23c-3-2026-03-04.xml")
    lines = [f"# Ruleset {ruleset_id}", ""]
    start, end, version = RULESET_WINDOW[ruleset_id]
    lines.append(f"[redação aplicável à data de revisão | versão: {version}]")
    lines.append("")
    provisions = []
    for block in blocks:
        text = common.normalize_ws(block["text"])
        if block["kind"] == "head":
            lines.append(f"## {text}")
            lines.append("")
            continue
        lines.append(f"[{block['id']}] {text}")
        lines.append("")
        provisions.append(
            {
                "provision_id": block["id"],
                "ruleset_id": ruleset_id,
                "doc": "sec-23c-3-2026-03-04.xml",
                "kind": block["kind"],
                "chapter": "",
                "section": "",
                "article": None,
                "text": text,
                "amended_by": None,
                "chars": len(text),
            }
        )
    return "\n".join(lines).rstrip() + "\n", provisions, {"dropped": [], "warnings": warnings}


# --------------------------------------------------------------------------
# All rulesets
# --------------------------------------------------------------------------
def build_all() -> tuple[list[str], dict]:
    out = common.rules_dir()
    notes = {
        "rulesets": {},
        "dropped_pg": {},
        "warnings": {},
        "reconstruction": {},
    }
    specs = [
        ("cvm175-fif@2026-03-04", ["pg", "a1"], set()),
        ("cvm175-fidc@2026-03-04", ["pg", "a2"], {"240", "247"}),
        ("cvm175-fidc@2026-03-05", ["pg", "a2"], {"247"}),
        ("cvm175-fidc@2026-11-01", ["pg", "a2"], set()),
        ("cvm175-fii@2026-03-04", ["pg", "a3"], set()),
        ("cvm175-fip@2026-03-04", ["pg", "a4"], set()),
        ("cvm175-etf@2026-03-04", ["pg", "a5"], set()),
    ]
    all_provisions = []
    all_dropped = []
    ids = []
    for ruleset_id, docs, excluded in specs:
        text, provisions, extra = build_cvm_ruleset(docs, excluded, ruleset_id)
        common.write_text(out / f"{ruleset_id}.md", text)
        all_provisions.extend(provisions)
        all_dropped.extend(extra["dropped"])
        notes["rulesets"][ruleset_id] = {
            "docs": docs,
            "provisions": len(provisions),
            "chars": len(text),
            "tokens_estimate": common.estimate_tokens(len(text)),
            "excluded_amendments": sorted(excluded),
        }
        notes["warnings"][ruleset_id] = extra["warnings"]
        ids.append(ruleset_id)

    text, provisions, extra = build_sec_ruleset(common.US_RULESET)
    common.write_text(out / f"{common.US_RULESET}.md", text)
    all_provisions.extend(provisions)
    notes["rulesets"][common.US_RULESET] = {
        "docs": ["sec"],
        "provisions": len(provisions),
        "chars": len(text),
        "tokens_estimate": common.estimate_tokens(len(text)),
        "excluded_amendments": [],
    }
    notes["warnings"][common.US_RULESET] = extra["warnings"]
    ids.append(common.US_RULESET)

    # Keep one row per (ruleset, provision); FIDC versions repeat the same IDs.
    common.write_jsonl(out / "provisions.jsonl", all_provisions)
    notes["dropped_pg"] = _dropped_summary(all_dropped)
    notes["reconstruction"] = _reconstruction_notes(out)
    common.write_text(out / "RULESET_NOTES.md", _notes_markdown(notes))
    return ids, notes


def _dropped_summary(dropped: list[dict]) -> dict:
    summary: dict[str, dict] = {}
    for row in dropped:
        key = f"{row['chapter']} / {row['section']}" if row["section"] else row["chapter"]
        entry = summary.setdefault(key, {"reason": row["reason"], "provisions": []})
        if row["provision_id"] not in entry["provisions"]:
            entry["provisions"].append(row["provision_id"])
    return summary


def _reconstruction_notes(out: Path) -> dict:
    """Compare the three FIDC versions to list which provisions changed."""
    versions = {}
    pattern = re.compile(r"^\[(cvm175-[^\]]+)\] (.+)$", re.MULTILINE)
    for name in ("cvm175-fidc@2026-03-04", "cvm175-fidc@2026-03-05", "cvm175-fidc@2026-11-01"):
        text = (out / f"{name}.md").read_text(encoding="utf-8")
        versions[name] = dict(pattern.findall(text))
    pre, after240, after247 = (
        versions["cvm175-fidc@2026-03-04"],
        versions["cvm175-fidc@2026-03-05"],
        versions["cvm175-fidc@2026-11-01"],
    )
    def changed(a, b):
        return sorted(pid for pid in set(a) & set(b) if a[pid] != b[pid])
    return {
        "changed_by_240": changed(pre, after240),
        "added_by_240": sorted(set(after240) - set(pre)),
        "removed_by_240": sorted(set(pre) - set(after240)),
        "changed_by_247": changed(after240, after247),
        "added_by_247": sorted(set(after247) - set(after240)),
        "removed_by_247": sorted(set(after240) - set(after247)),
        "texts_pre": {pid: pre.get(pid) for pid in changed(pre, after247)},
    }


def _notes_markdown(notes: dict) -> str:
    lines = [
        "# Ruleset notes",
        "",
        "Generated by `python3 -m casegen.rules`. Do not edit by hand.",
        "",
        "## Size and token estimates",
        "",
        "Token estimates use chars/3.6, as requested in the plan.",
        "",
        "| Ruleset | Provisions | Characters | Est. tokens | Excluded amendments |",
        "|---|---:|---:|---:|---|",
    ]
    for ruleset_id, info in notes["rulesets"].items():
        excluded = ", ".join(info["excluded_amendments"]) or "none"
        lines.append(
            f"| `{ruleset_id}` | {info['provisions']} | {info['chars']:,} | "
            f"{info['tokens_estimate']:,} | {excluded} |"
        )
    lines += [
        "",
        "## Dropped Parte Geral sections (every ruleset)",
        "",
        "The Parte Geral is shared by all Brazilian rulesets. The annex for the fund",
        "type is always kept whole. Dropped sections:",
        "",
        "| Section | Provisions | Reason |",
        "|---|---|---|",
    ]
    for section, info in notes["dropped_pg"].items():
        lines.append(
            f"| {section} | {len(info['provisions'])} | {info['reason']} |"
        )
    lines += [
        "",
        "Everything else in the Parte Geral is kept: definitions, mandatory",
        "regulamento content, prohibitions, concentration limits, fees and charges,",
        "disclosure, cotistas/assembleia, and administrador/gestor duties.",
        "",
        "## FIDC reconstruction (Resoluções CVM 240/26 and 247/26)",
        "",
        "The consolidated Anexo II PDF already contains both amendments: it prints",
        "the superseded wording first, the current wording second, and then a note",
        "such as `Alínea \"e\" com redação dada pela Resolução CVM nº 240`. The parser",
        "assigns every block between the repeated ID and that note (children",
        "included) to the new variant. The three versions are then selected by",
        "excluding amendment numbers:",
        "",
        "- `fidc@2026-03-04` (before 240; in force until 2026-03-04): excludes 240 and 247.",
        "- `fidc@2026-03-05` (240 in force 2026-03-05, before 247): excludes 247 only.",
        "- `fidc@2026-11-01` (247 in force 2026-11-01): keeps every amendment.",
        "",
        "Reconstructed changes:",
        "",
        "Resolução 240/26 changes the text of: "
        + (", ".join(f"`{pid}`" for pid in notes["reconstruction"]["changed_by_240"]) or "none")
        + "; adds: " + (", ".join(f"`{pid}`" for pid in notes["reconstruction"]["added_by_240"]) or "none")
        + "; removes: " + (", ".join(f"`{pid}`" for pid in notes["reconstruction"]["removed_by_240"]) or "none") + ".",
        "",
        "Resolução 247/26 changes the text of: "
        + (", ".join(f"`{pid}`" for pid in notes["reconstruction"]["changed_by_247"]) or "none")
        + "; adds: " + (", ".join(f"`{pid}`" for pid in notes["reconstruction"]["added_by_247"]) or "none")
        + "; removes: " + (", ".join(f"`{pid}`" for pid in notes["reconstruction"]["removed_by_247"]) or "none") + ".",
        "",
        "The pre-240 wording kept for the changed provisions is reproduced in the",
        "generated `cvm175-fidc@2026-03-04.md`, so the reconstruction is auditable.",
        "",
        "| Provision | Reconstructed wording used before the amendment |",
        "|---|---|",
    ]
    for pid, text in notes["reconstruction"]["texts_pre"].items():
        lines.append(f"| `{pid}` | {text.replace('|', '/')[:300]} |")
    lines += [
        "",
        "### Uncertainty",
        "",
        "- The FIDC Anexo II consolidated text prints both variants; the old variant is",
        "  used verbatim. No wording was paraphrased or invented.",
        "- The reconstruction depends on the layout of the CVM consolidated PDF",
        "  (pdftotext output). Any note that could not be paired with a repeated",
        "  provision is listed under `Warnings` below.",
        "- Article 28 of Anexo II is renumbered by 187/23 (`Parágrafo único` becomes",
        "  `§ 1º`). The old-numbered copy is dropped; this amendment predates the",
        "  rule cutoff, so all three FIDC versions are unaffected.",
        "- Resolução 247/26 enters into force on 2026-11-01 (art. 5), although it was",
        "  published on 2026-10-06. The window 2026-03-05..2026-10-31 therefore uses",
        "  the 2026-03-05 ruleset.",
        "- Parts of the Parte Geral carry earlier amendments (181/23, 184/23,",
        "  187/23, 200/24). The last printed variant is taken as current; the exact",
        "  in-force date of each individual provision is not reconstructed, only the",
        "  ruleset-level window is stated.",
        "- `sec-23c-3@2021-08-01` is the eCFR version in force since 2021-08-01; no",
        "  later change exists, so US filings always use it.",
        "",
        "## Warnings",
        "",
    ]
    any_warning = False
    for ruleset_id, warnings in notes["warnings"].items():
        if warnings:
            any_warning = True
            lines.append(f"### `{ruleset_id}`")
            lines.append("")
            for warning in warnings:
                lines.append(f"- {warning}")
            lines.append("")
    if not any_warning:
        lines.append("None: every amendment note was paired with a provision.")
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Build the fixed rules sets.")
    parser.add_argument("--inputs", help="inputs directory")
    parser.add_argument("--out", help="output directory")
    args = parser.parse_args(argv)
    if args.inputs:
        import os

        os.environ["CASEGEN_INPUTS"] = args.inputs
    if args.out:
        import os

        os.environ["CASEGEN_OUT"] = args.out
    ids, notes = build_all()
    for ruleset_id in ids:
        info = notes["rulesets"][ruleset_id]
        print(
            f"{ruleset_id}: {info['provisions']} provisions, "
            f"{info['chars']:,} chars, ~{info['tokens_estimate']:,} tokens"
        )
    print(f"wrote {len(ids)} rulesets to {common.rules_dir()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
