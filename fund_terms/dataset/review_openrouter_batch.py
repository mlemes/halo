"""Check and replay source-bound evidence from an OpenRouter Luna Batch review."""
from __future__ import annotations

import json
import hashlib
from decimal import Decimal, InvalidOperation
from pathlib import Path
import re
import unicodedata

from review_pdf_evidence import canonical, digest, positioned_rows

PROVIDER = "openrouter-luna-batch"
MODEL = "openai/gpt-6-luna:batch"
LIVE_PROVIDER = "openrouter-luna-live"
LIVE_MODEL = "openai/gpt-6-luna"
MODEL_VERSIONS = {MODEL, LIVE_MODEL, "openai/gpt-6-luna-20260922", "openai/gpt-6-luna-20260922:batch",
                  "gpt-6-luna", "gpt-6-luna-2026-09-22", "gpt-6-luna-20260922"}
NUMERIC = re.compile(r"[+−–-]?\s*\d+(?:[.,]\d+)*(?:\s*[%‰])?")
ARTICLE_HEADING = re.compile(r"\s*(Artigo [0-9]+\.)(?=\s|$)", re.IGNORECASE)
LOCATOR_WORDS = {"row", "column", "chapter", "section", "label", "left", "right", "body",
                 "footer", "header", "fund", "name", "table", "cell", "page", "phone", "number",
                 "and", "the", "of", "on", "clause", "contact", "line", "heading", "subsection"}
LABEL_TRANSLATIONS = {"consultation": "consulta", "period": "prazo", "class": "classe",
                      "subclass": "subclasse", "regulation": "regulamento", "parts": "partes"}
VISUAL_SOURCE_GAP = re.compile(
    r"\bonly (?:as |its |the )?(?:parsed|extracted) text\b|"
    r"\b(?:parsed|extracted) (?:source )?text, not (?:a|the)\b|"
    r"\b(?:image|visual page) (?:is|was) not (?:included|available|provided|received)\b|"
    r"\bno rendered (?:PDF )?page to inspect\b|"
    r"\bnão foi disponibilizada a imagem\b|"
    r"\bnot (?:a (?:view|visual)|(?:the )?original page image)\b|"
    r"\bwithout (?:the )?(?:original |page )?image\b", re.IGNORECASE,
)
RASTER_TRANSPORT = "lossless-original-pdf-144dpi-v1"


def reports_visual_source_gap(decision: dict) -> bool:
    return bool(VISUAL_SOURCE_GAP.search(decision.get("rationale") or ""))


def literal_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def visual_followup_id(custom_id: str) -> str:
    return "br-visual-followup-" + digest(canonical([custom_id, RASTER_TRANSPORT]))


def values(text: str) -> list[str]:
    return [re.sub(r"\s+", "", token).replace("−", "-").replace("–", "-")
            for token in NUMERIC.findall(text)]


def words(text: str) -> set[str]:
    value = "".join(char for char in unicodedata.normalize("NFKD", text.casefold())
                    if not unicodedata.combining(char))
    return set(re.findall(r"[^\W\d_]+", value))


def output_text(row: dict, custom_id: str, status: str) -> tuple[dict, str]:
    if row.get("custom_id") != custom_id:
        raise ValueError("OpenRouter response has a different physical-page request ID")
    response = row.get("response") or {}
    body = response.get("body") or {}
    if (response.get("status_code") not in (None, 200) or body.get("status") != status
            or body.get("model") not in MODEL_VERSIONS):
        raise ValueError("OpenRouter response lacks a complete Luna Batch result")
    output = [part["text"] for item in body.get("output", []) if item.get("type") == "message"
              for part in item.get("content", []) if part.get("type") == "output_text"]
    if len(output) != 1:
        raise ValueError("OpenRouter response lacks one structured fidelity decision")
    return body, output[0]


def result_json(row: dict, custom_id: str) -> dict:
    _, raw = output_text(row, custom_id, "completed")
    return normalized_evidence(json.loads(raw))


def normalized_evidence(decision: dict, *, allow_evidence_only: bool = False) -> dict:
    if isinstance(decision, dict) and "v" in decision:
        try:
            decision = {"verdict": decision["v"], "rationale": decision["why"], "rows": [
                {"candidate_line": row["id"], "source_label": row["label"],
                 "source_top_percent": row["y"], "cells": [
                     {"column": cell["at"], "source_value": cell["s"], "draft_value": cell["d"]}
                     for cell in row["cells"]]}
                for row in decision["rows"]]}
        except (KeyError, TypeError) as exc:
            raise ValueError("OpenRouter response has malformed compact row evidence") from exc
    allowed = {"PASS", "FAIL", "UNCERTAIN"}
    if allow_evidence_only:
        allowed.add("EVIDENCE_ONLY")
    if (not isinstance(decision, dict) or decision.get("verdict") not in allowed
            or not isinstance(decision.get("rows"), list)):
        raise ValueError("OpenRouter response has malformed source evidence")
    return decision


def truncated_evidence(row: dict, custom_id: str) -> dict:
    body, raw = output_text(row, custom_id, "incomplete")
    if (body.get("incomplete_details") or {}).get("reason") != "max_output_tokens":
        raise ValueError("OpenRouter incomplete response is not a recognized token cutoff")
    match = re.search(r'"rows"\s*:\s*\[', raw)
    if not match:
        raise ValueError("OpenRouter incomplete result omitted readable row evidence")
    prefix = json.loads(raw[:match.end()] + "]}")
    remaining = raw[match.end():].lstrip()
    decoder = json.JSONDecoder()
    while remaining.startswith("{"):
        try:
            next_row, end = decoder.raw_decode(remaining)
        except json.JSONDecodeError:
            break
        prefix["rows"].append(next_row)
        remaining = remaining[end:].lstrip()
        if not remaining.startswith(","):
            break
        remaining = remaining[1:].lstrip()
    return normalized_evidence(prefix)


def supplemented_decision(primary: dict, custom_id: str, supplement: dict, supplements_id: str, missing_ids: list[int]) -> dict:
    old = truncated_evidence(primary, custom_id)
    _, raw = output_text(supplement, supplements_id, "completed")
    followup = normalized_evidence(json.loads(raw), allow_evidence_only=True)
    reported = [row["candidate_line"] for row in followup["rows"]]
    if (followup["verdict"] != "EVIDENCE_ONLY" or not missing_ids
            or len(reported) != len(missing_ids) or set(reported) != set(missing_ids)
            or set(missing_ids) & {row["candidate_line"] for row in old["rows"]}):
        raise ValueError("OpenRouter supplement did not cover only the unanswered page questions")
    return {**old, "rows": [*old["rows"], *followup["rows"]]}


def visual_followup_decision(primary: dict, custom_id: str, followup: dict) -> dict:
    body = (primary.get("response") or {}).get("body") or {}
    previous = (truncated_evidence(primary, custom_id) if body.get("status") == "incomplete"
                else result_json(primary, custom_id))
    if previous["verdict"] != "UNCERTAIN" or not reports_visual_source_gap(previous):
        raise ValueError("OpenRouter original response has no established missing visual review")
    result = followup.get("result")
    if not isinstance(result, dict):
        raise ValueError("OpenRouter follow-up has no response")
    completion = followup.get("completion")
    if completion:
        topics = completion["missing_ids"]
        visual_id = visual_followup_id(custom_id)
        completion_id = "br-supplement-" + digest(canonical([visual_id, topics]))
        return supplemented_decision(result, visual_id, completion["result"], completion_id, topics)
    return result_json(result, visual_followup_id(custom_id))


def article_body_matches(expected, line, label, cells, nearby) -> bool:
    """Bind an exact prose row when its evidence states the Article separately."""
    if not ARTICLE_HEADING.fullmatch(label) or len(cells) != 1 or cells[0]["column"].casefold() != "body text":
        return False

    row = next((item for item in expected if item["draft_line"] == line and nearby(item)), None)
    if row is None:
        return False
    for heading in reversed(expected):
        if heading["draft_line"] <= line:
            match = ARTICLE_HEADING.match(heading["text"])
            if match:
                break
    else:
        return False
    if match.group(1).casefold() != label.casefold():
        return False

    body = literal_text(row["text"][match.end():] if row is heading else row["text"])
    cell = cells[0]
    return bool(body) and body == literal_text(cell["source_value"]) == literal_text(cell["draft_value"])


def exact_prose_span(expected, line, cells, nearby):
    """Resolve a verbatim quote of two adjacent physical prose lines."""
    if len(cells) != 1 or cells[0]["column"].casefold() not in {"body text", "texto"}:
        return set()
    index = next((i for i, row in enumerate(expected) if row["draft_line"] == line), len(expected))
    pair = expected[index:index + 2]
    if len(pair) != 2:
        return set()
    first, second = pair
    if (second["draft_line"] != line + 1 or not nearby(first) or first["gutters"] or second["gutters"]
            or abs(first["bbox"][0] - second["bbox"][0]) > 3):
        return set()
    lead = second["bbox"][1] - first["bbox"][1]
    glyph_height = max(row["bbox"][3] - row["bbox"][1] for row in pair)
    if not 0 < lead <= 2 * glyph_height:
        return set()

    body = literal_text(" ".join(row["text"] for row in pair))
    cell = cells[0]
    if body == literal_text(cell["source_value"]) == literal_text(cell["draft_value"]):
        return {row["draft_line"] for row in pair if values(row["text"])}
    return set()


def anchored_numeric_rows(expected: list[dict], decision: dict, page_height: float) -> set[int]:
    if decision.get("verdict") != "PASS" or not decision.get("rationale"):
        raise ValueError("OpenRouter did not approve the exact visual page")
    if page_height <= 0:
        raise ValueError("Native source has no usable page coordinate space")
    numeric = {row["draft_line"]: row for row in expected if values(row["text"])}
    assigned = set()
    spans = set()
    for row in decision["rows"]:
        line = row.get("candidate_line")
        if type(line) is not int:
            raise ValueError("OpenRouter source row locator is invalid")
        cells = row.get("cells") or []
        if (not cells or any(not isinstance(c.get(field), str) or not c[field].strip()
                             for c in cells for field in ("column", "source_value", "draft_value"))):
            raise ValueError("OpenRouter row lacks source values, draft values or field locations")
        extracted = [v for cell in cells for v in values(cell["source_value"])]
        transcribed = [v for cell in cells for v in values(cell["draft_value"])]
        if extracted != transcribed:
            raise ValueError("OpenRouter row values disagree with ordered original source glyphs")
        location = row.get("source_top_percent")
        if type(location) not in (int, float) or not 0 <= location <= 100:
            raise ValueError("OpenRouter source row has an invalid physical location")
        # A label may wrap immediately above or below its value in the source.
        label = row.get("source_label", "")
        if not isinstance(label, str) or not label.strip():
            raise ValueError("OpenRouter numeric evidence is missing the source label")
        label_words = words(label) - LOCATOR_WORDS

        def neighborhood(physical_line):
            return words(" ".join(r["text"] for r in expected if abs(r["draft_line"] - physical_line) <= 2))

        def nearby(source):
            return abs(100 * source["bbox"][1] / page_height - location) <= 5

        def label_matches(physical_line):
            context = neighborhood(physical_line)
            return all(word in context or LABEL_TRANSLATIONS.get(word) in context for word in label_words)

        if article_body_matches(expected, line, label, cells, nearby):
            if line in numeric:
                if line in assigned:
                    raise ValueError("OpenRouter source evidence repeated a physical row")
                assigned.add(line)
            continue

        span = exact_prose_span(expected, line, cells, nearby)
        if span:
            if span & spans:
                raise ValueError("OpenRouter source evidence repeated a physical prose span")
            spans.update(span)
            continue

        if not extracted:
            # Older replies occasionally cite a visible Roman clause. Verify it
            # separately so it cannot masquerade as any omitted numeric row.
            cites = [re.fullmatch(r"([IVXLCDM]+)\s*[.)–−-]*", c["source_value"].strip(), re.I) for c in cells]
            if not all(cites) or any(c["source_value"] != c["draft_value"] for c in cells):
                raise ValueError("OpenRouter cited a nonnumeric value without an exact source match")
            citations = [m.group(1) for m in cites]
            romans = [r for r in expected if nearby(r) and label_matches(r["draft_line"])
                      and all(re.match(rf"\s*{re.escape(value)}\b", r["text"], re.I) for value in citations)]
            if len(romans) != 1:
                raise ValueError("OpenRouter Roman clause evidence has no unique physical source match")
            continue
        aligned = [key for key, source in numeric.items() if values(source["text"]) == extracted and nearby(source)]
        if not aligned:
            raise ValueError("OpenRouter row values disagree with ordered original source glyphs or coordinates")
        grounded = [key for key in aligned if label_matches(key)]
        if not grounded:
            raise ValueError("OpenRouter evidence cited text unrelated to the physical source row")
        if line in grounded:
            key = line
        elif len(grounded) == 1:
            key = grounded[0]
        else:
            raise ValueError("OpenRouter source row could not be aligned uniquely")
        if key in assigned:
            raise ValueError("OpenRouter source evidence repeated a physical row")
        assigned.add(key)
        if not label_words and numeric[key]["gutters"] and len(extracted) > 1:
            column_words = words(" ".join(c["column"] for c in cells)) - LOCATOR_WORDS
            if not column_words & neighborhood(key):
                raise ValueError("OpenRouter table evidence lacks traceable row or column labels")
    return assigned | spans


def verified_rows(expected: list[dict], decision: dict, page_height: float) -> int:
    assigned = anchored_numeric_rows(expected, decision, page_height)
    if {row["draft_line"] for row in expected if values(row["text"])} != assigned:
        raise ValueError("OpenRouter omitted material numeric rows from the page evidence")
    return len(assigned)


def positional_evidence(source: Path, physical: int, candidate: bytes) -> tuple[str, list[dict], float]:
    from contextlib import closing
    import pypdfium2

    expected = positioned_rows(source, physical, candidate)
    with closing(pypdfium2.PdfDocument(source)) as doc:
        with closing(doc[physical - 1]) as pdf_page:
            height = pdf_page.get_height()
    return digest(canonical({"rows": expected, "page_height": height})), expected, height


def response_id(evidence: dict) -> bool:
    ident = str(evidence.get("batch_id", ""))
    if evidence.get("transport") != "live-png":
        return bool(re.fullmatch(r"batch-[A-Za-z0-9_-]+", ident))
    result = evidence.get("page_result", evidence.get("result")) or {}
    body = (result.get("response") or {}).get("body") or {}
    return (bool(re.fullmatch(r"(?:gen|resp)[-_][A-Za-z0-9_-]+", ident))
            and body.get("id") == ident and body.get("model") in {LIVE_MODEL, "openai/gpt-6-luna-20260922"})


def original_raster_hashes(source: Path, physical: int) -> tuple[str, str]:
    from contextlib import closing
    from io import BytesIO
    import pypdfium2

    with closing(pypdfium2.PdfDocument(source)) as document, closing(document[physical - 1]) as page:
        with closing(page.render(scale=2)) as raster:
            image = raster.to_pil().convert("RGB")
            encoded = BytesIO()
            image.save(encoded, format="PNG")
            return digest(image.tobytes()), digest(encoded.getvalue())


def replay(root: Path, entry: dict, source: Path, physical: int, candidate: bytes) -> dict:
    from build_markdown import read_proof_file, unique_json_object

    sha = entry["source_sha256"]
    with source.open("rb") as original:
        if hashlib.file_digest(original, "sha256").hexdigest() != sha:
            raise ValueError("OpenRouter proof source original digest changed")
    raw = read_proof_file(root, f"receipts/{sha}/p{physical:04d}.json")
    if digest(raw) != entry["provider_reply_sha256"]:
        raise ValueError("OpenRouter response receipt digest changed")
    receipt = json.loads(raw, object_pairs_hook=unique_json_object)
    live = receipt.get("transport") == "live-png"
    provider, model = (LIVE_PROVIDER, LIVE_MODEL) if live else (PROVIDER, MODEL)
    media = "source_png_sha256" if live else "native_pdf_sha256"
    if (receipt.get("provider") != provider or entry.get("provider") != provider or receipt.get("route") != "OpenAI"
            or receipt.get("model") != model or receipt.get("is_byok") is not False
            or receipt.get("source_sha256") != sha or receipt.get("physical_page") != physical
            or receipt.get("draft_sha256") != entry["draft_sha256"]
            or receipt.get("request_sha256") != entry["request_sha256"]
            or any(not re.fullmatch(r"[a-f0-9]{64}", str(receipt.get(field, "")))
                   for field in ("batch_result_sha256", media))
            or not response_id(receipt)):
        raise ValueError("OpenRouter receipt lacks the pinned source, page, model or response identity")
    if live and original_raster_hashes(source, physical) != (receipt.get("source_pixels_sha256"), receipt.get(media)):
        raise ValueError("OpenRouter live original page image changed")
    try:
        charge = Decimal(str(receipt.get("batch_charge_usd")))
    except InvalidOperation as exc:
        raise ValueError("OpenRouter receipt has invalid batch accounting") from exc
    cap = Decimal("8") if live else Decimal("8.30")
    if not charge.is_finite() or not 0 <= charge <= cap:
        raise ValueError("OpenRouter receipt exceeds the approved cap")
    custom_id = "br-" + digest(f"{sha}:{physical}:{entry['draft_sha256']}".encode())
    extra = receipt.get("supplement")
    if extra and extra.get("kind") == "visual":
        bindings = ("batch_result_sha256", "request_sha256", "raster_media_sha256", "source_pixels_sha256",
                    "diagnostic_receipt_sha256")
        if (any(not re.fullmatch(r"[a-f0-9]{64}", str(extra.get(field, ""))) for field in bindings)
                or not response_id(extra)):
            raise ValueError("OpenRouter follow-up lacks its image and diagnostic bindings")
        from contextlib import closing
        import pypdfium2

        with closing(pypdfium2.PdfDocument(source)) as doc, closing(doc[physical - 1]) as page:
            with closing(page.render(scale=2)) as raster:
                if digest(raster.to_pil().convert("RGB").tobytes()) != extra["source_pixels_sha256"]:
                    raise ValueError("OpenRouter follow-up source image changed")
        if extra.get("transport") == "live-png" and original_raster_hashes(source, physical)[1] != extra["raster_media_sha256"]:
            raise ValueError("OpenRouter live follow-up image changed")
        decision = visual_followup_decision(receipt["page_result"], custom_id, extra)
        try:
            followup_charge = Decimal(str(extra.get("batch_charge_usd")))
        except InvalidOperation as exc:
            raise ValueError("OpenRouter follow-up lacks finite payment accounting") from exc
        if (reports_visual_source_gap(decision) or not followup_charge.is_finite()
                or not 0 <= followup_charge or charge + followup_charge > Decimal("8.30")):
            raise ValueError("OpenRouter follow-up still lacks visual access or exceeds the batch cap")
        completion = extra.get("completion")
        if completion:
            continuation_fields = ("batch_result_sha256", "request_sha256", "raster_media_sha256")
            if (completion.get("source_pixels_sha256") != extra["source_pixels_sha256"]
                    or any(not re.fullmatch(r"[a-f0-9]{64}", str(completion.get(field, "")))
                           for field in continuation_fields)
                    or not response_id(completion)):
                raise ValueError("OpenRouter continuation lacks verified original raster provenance")
            if (completion.get("transport") == "live-png"
                    and original_raster_hashes(source, physical)[1] != completion["raster_media_sha256"]):
                raise ValueError("OpenRouter live continuation image changed")
            try:
                continuation_charge = Decimal(str(completion.get("batch_charge_usd")))
            except InvalidOperation as exc:
                raise ValueError("OpenRouter continuation lacks finite payment accounting") from exc
            if (not continuation_charge.is_finite() or continuation_charge < 0
                    or charge + followup_charge + continuation_charge > Decimal("8.30")):
                raise ValueError("OpenRouter continued review exceeds the batch cap")
    elif extra:
        if extra.get("transport") == "live-png" and (
                not response_id(extra) or original_raster_hashes(source, physical)
                != (extra.get("source_pixels_sha256"), extra.get("raster_media_sha256"))):
            raise ValueError("OpenRouter live numeric follow-up image changed")
        topic_ids = extra["missing_ids"]
        extra_id = "br-supplement-" + digest(canonical([custom_id, topic_ids]))
        decision = supplemented_decision(receipt["page_result"], custom_id, extra["result"], extra_id, topic_ids)
    else:
        decision = result_json(receipt["page_result"], custom_id)
    if digest(canonical(decision)) != entry["response_sha256"]:
        raise ValueError("OpenRouter fidelity decision digest changed")
    coordinates, rows, height = positional_evidence(source, physical, candidate)
    if coordinates != entry["evidence_sha256"]:
        raise ValueError("OpenRouter original PDF positional evidence changed")
    checked = verified_rows(rows, decision, height)
    metadata = {**entry, "provider": provider, "model": model, "decision": "PASS", "numeric_rows_checked": checked,
            "batch_id": receipt["batch_id"], "batch_result_sha256": receipt["batch_result_sha256"],
            media: receipt[media], "batch_charge_usd": receipt["batch_charge_usd"]}
    if live:
        metadata.update(transport="live-png", generation_id=receipt["batch_id"],
                        source_pixels_sha256=receipt["source_pixels_sha256"])
    if extra and extra.get("kind") == "visual":
        metadata["visual_followup"] = {key: extra[key] for key in (*bindings, "batch_id", "batch_charge_usd")}
        if extra.get("transport"):
            metadata["visual_followup"]["transport"] = extra["transport"]
        if extra.get("completion"):
            metadata["visual_followup"]["continuation"] = {
                key: extra["completion"][key] for key in (*continuation_fields, "batch_id", "batch_charge_usd")
            }
            if extra["completion"].get("transport"):
                metadata["visual_followup"]["continuation"]["transport"] = extra["completion"]["transport"]
    return metadata
