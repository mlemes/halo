# SPDX-License-Identifier: Apache-2.0
"""Mark document passages with printed identifiers and collect a train-only diagnostic rollout batch.

The markers are visible in the prompt, so the policy can cite a short identifier instead of copying a clause. The
document, rules and date footer stay byte-identical, and the map holds the original slices so their concatenation is
the original document body.
"""

import argparse
import json
import re
import sys
from collections import Counter
from itertools import pairwise
from pathlib import Path

import audited_rl

MODEL = "v6-sft"
TARGET = 800
FORMATS = {
    "BR": ("[CONTEXTO REGULATÓRIO]", "[DOCUMENTO]", "Data de revisão:"),
    "US": ("[REGULATORY CONTEXT]", "[DOCUMENT]", "Review date:"),
}
INSTRUCTIONS = {
    "BR": "Use os identificadores impressos no início dos trechos (doc-####) em clause_id e document_evidence_ids. "
    "Em provision_ids use somente os IDs das normas aplicáveis no contexto regulatório. "
    "Para cada edição, copie current_span literalmente do documento sem os marcadores. Escreva a correção em replacement_span.",
    "US": "Use the identifiers printed at the start of passages (doc-####) in clause_id and document_evidence_ids. "
    "For provision_ids use only IDs of applicable rules in the regulatory context. "
    "For each edit, copy current_span verbatim from the document without the markers. Write the correction in replacement_span.",
}


def _lines(text: str, marker: str) -> list[int]:
    return [match.start() for match in re.finditer(rf"(?m)^{re.escape(marker)}$", text)]


def mark(text: str, country: str) -> tuple[str, dict[str, str]]:
    """Return the marked prompt and the original passage each printed identifier stands for."""
    if country not in FORMATS or not isinstance(text, str) or not text:
        raise ValueError("expected a known country and a non-empty prompt")
    if re.search(r"doc-\d{4}", text):
        raise ValueError("prompt already carries doc-#### identifiers")
    context, document, date = FORMATS[country]
    other = FORMATS["US" if country == "BR" else "BR"]
    starts, bodies = _lines(text, context), _lines(text, document)
    if len(starts) != 1 or len(bodies) != 1 or _lines(text, other[0]) or _lines(text, other[1]):
        raise ValueError(f"expected one {context} and one {document} in {country}")
    body_start = bodies[0] + len(document) + 1
    if starts[0] >= bodies[0] or text[body_start - 1 : body_start] != "\n":
        raise ValueError("expected the regulatory context followed by a document header and newline")
    footer = [
        m
        for m in re.finditer(rf"(?m)^{re.escape(date)} \d{{4}}-\d{{2}}-\d{{2}}$", text)
        if not text[m.end() :].strip()
    ]
    if not footer or footer[-1].start() <= body_start:
        raise ValueError("expected a final date footer after the document")
    body = text[body_start : footer[-1].start()]
    if not body.strip():
        raise ValueError("document is empty")
    bounds, size, offset = [0], 0, 0
    for line in body.splitlines(keepends=True):
        if size >= TARGET and line.strip():
            bounds.append(offset)
            size = 0
        size, offset = size + len(line), offset + len(line)
    bounds.append(len(body))
    tags = []
    for index, (lo, hi) in enumerate(pairwise(bounds), 1):
        position = lo
        for line in body[lo:hi].splitlines(keepends=True):
            if line.strip():
                tags.append((position, f"[doc-{index:04d}] "))
                break
            position += len(line)
    marked = body
    for position, tag in reversed(tags):
        marked = marked[:position] + tag + marked[position:]
    mapping = {f"doc-{index:04d}": body[lo:hi] for index, (lo, hi) in enumerate(pairwise(bounds), 1)}
    if "".join(mapping.values()) != body:
        raise ValueError("passage map does not reconstruct the document body")
    anchored = text[:body_start] + marked + text[footer[-1].start() :]
    return anchored[: starts[0]] + INSTRUCTIONS[country] + "\n" + anchored[starts[0] :], mapping


def prompts(train: Path) -> list[dict]:
    """The marked audited prompt rows of blocks 5-8, in pool order."""
    selected = audited_rl._load_pool(train, audited_rl.DEFAULT_POOL, 8)
    early, late = selected[: audited_rl.BLOCK_SIZE * 4], selected[audited_rl.BLOCK_SIZE * 4 :]
    if any(entry["block"] not in ("5", "6", "7", "8") for entry, _ in late):
        raise ValueError("expected blocks 5-8")
    ids = [case["id"] for _, case in late]
    if len(set(ids)) != 192 or set(ids) & {case["id"] for _, case in early}:
        raise ValueError("expected 192 unique IDs outside blocks 1-4")
    counts = Counter((entry["country"], audited_rl.STRATUM_VERDICT[entry["stratum"]]) for entry, _ in late)
    if len(counts) != 6 or any(count != 32 for count in counts.values()):
        raise ValueError(f"expected 32 rows for each country/verdict, got {dict(counts)}")
    original = {case["messages"][0]["content"] for _, case in late}
    if len(original) != 192 or any(case["messages"][0]["content"] in original for _, case in early):
        raise ValueError("repeated original prompt")
    rows = []
    for entry, case in late:
        if (
            case["country"] != entry["country"]
            or json.loads(case["messages"][1]["content"])["overall"] != audited_rl.STRATUM_VERDICT[entry["stratum"]]
        ):
            raise ValueError(f"{case['id']}: case country or verdict differs from the pool")
        marked, _ = mark(case["messages"][0]["content"], entry["country"])
        rows.append({"case_id": case["id"], "prompt": [{"role": "user", "content": marked}]})
    old_text = {row["prompt"][0]["content"] for row in audited_rl._prompts([case for _, case in early])}
    seen = {row["prompt"][0]["content"] for row in rows}
    if len(seen) != 192 or seen & old_text:
        raise ValueError("marked prompt contents are not unique and disjoint from blocks 1-4")
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    export = stages.add_parser("export", help="write the marked blocks 5-8 prompt JSONL")
    generation = stages.add_parser("collect", help="sample four seeded answers for every marked prompt")
    for stage in (export, generation):
        stage.add_argument("--train", type=Path, required=True)
    export.add_argument("--out", type=Path, required=True)
    generation.add_argument("--prompts", type=Path, required=True)
    generation.add_argument("--out", type=Path, required=True)
    generation.add_argument("--model-dir", type=Path, required=True, help="local export of the V6 SFT checkpoint")
    generation.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    generation.add_argument("--concurrency", type=int, default=1)
    generation.add_argument("--timeout", type=float, default=3600.0)
    args = parser.parse_args(argv)

    try:
        rows = prompts(args.train)
        if args.stage == "export":
            digest = audited_rl._write_jsonl(args.out, rows)
            print(json.dumps({"rows": len(rows), "prompts_sha256": digest}))  # noqa: T201
            return 0
        recorded, _ = audited_rl._parse_jsonl(args.prompts)
        if recorded != rows:
            raise ValueError("--prompts differs from the regenerated marked prompts")
        if not re.fullmatch(r"http://(?:127\.0\.0\.1|localhost|\[::1\])(?::[0-9]{1,5})?/v1/?", args.base_url):
            raise ValueError("--base-url must be a loopback address")
        import httpx  # noqa: PLC0415
        from build_groups import halo_measurer  # noqa: PLC0415

        from fund_terms.results import signal_v6  # noqa: PLC0415

        audited_rl._checkpoint(MODEL, signal_v6.REVISION, args.model_dir, signal_v6.EXPORT)
        measurer = halo_measurer(str(args.model_dir))
        with httpx.Client(base_url=args.base_url, timeout=args.timeout, trust_env=False) as client:
            audited_rl.collect(
                client,
                rows,
                args.out,
                model=MODEL,
                revision=signal_v6.REVISION,
                export_sha256=signal_v6.EXPORT,
                measurer=measurer,
                concurrency=args.concurrency,
            )
        print(json.dumps({"rows": len(rows), "rollouts": str(args.out)}))  # noqa: T201
        return 0
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f"visible_ids.py {args.stage}: {error}", file=sys.stderr)  # noqa: T201
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
