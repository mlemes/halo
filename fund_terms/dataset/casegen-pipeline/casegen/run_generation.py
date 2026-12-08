"""Send the generator requests to OpenRouter (or a fake client in tests).

Run:
  python3 -m casegen.run_generation --dry-run --pilot 10
  python3 -m casegen.run_generation --pilot 10
  python3 -m casegen.run_generation --split train --concurrency 8
  python3 -m casegen.run_generation --retry-rejected
  python3 -m casegen.run_generation --model deepseek/deepseek-v4.1-flash --provider baseten

The API key is read from OPENROUTER_API_KEY at call time and is never printed,
logged or written.  A receipt per filing lives in out/receipts/<sha256>.json;
an existing successful receipt is never requested again.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import os
import random
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

from . import common, prompts

URL = "https://openrouter.ai/api/v1/chat/completions"
MAX_HTTP_RETRIES = 4
MAX_VALIDATION_RETRIES = 2


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def apply_routing(body: dict, model: str | None = None, provider: str | None = None) -> dict:
    """Return the request body routed to `provider` and/or sent as `model`.

    Only these two fields change; prompts, messages and the other request
    settings are left exactly as the split row built them.
    """
    if provider:
        body = dict(body, provider={"only": [provider], "allow_fallbacks": False})
    if model:
        body = dict(body, model=model)
    return body


def receipts_dir():
    path = common.out_dir() / "receipts"
    path.mkdir(parents=True, exist_ok=True)
    return path


def requests_dir():
    path = common.out_dir() / "requests"
    path.mkdir(parents=True, exist_ok=True)
    return path


def http_client(body: dict, timeout: float = 900.0) -> dict:
    """One blocking POST.  Returns a plain dict, never raises for HTTP errors."""
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("OPENROUTER_API_KEY is not set; use --dry-run to only write requests")
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        URL,
        data=data,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    started = _now()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            text = response.read().decode("utf-8", errors="replace")
            return {"status": response.status, "text": text, "started_at": started, "finished_at": _now()}
    except urllib.error.HTTPError as error:
        text = error.read().decode("utf-8", errors="replace")
        return {
            "status": error.code,
            "text": text,
            "error": f"HTTP {error.code}",
            "retry_after": error.headers.get("Retry-After") if error.headers else None,
            "started_at": started,
            "finished_at": _now(),
        }
    except Exception as error:  # timeouts, DNS, connection resets
        return {
            "status": None,
            "text": "",
            "error": f"{type(error).__name__}: {error}",
            "started_at": started,
            "finished_at": _now(),
        }


def load_receipt(sha: str) -> dict | None:
    path = receipts_dir() / f"{sha}.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def successful(receipt: dict | None) -> bool:
    if not receipt or not receipt.get("attempts"):
        return False
    last = receipt["attempts"][-1]
    return last.get("http_status") == 200 and last.get("parsed", False)


def _retryable(result: dict) -> bool:
    status = result.get("status")
    return status is None or status == 429 or (isinstance(status, int) and status >= 500)


def _sleep_for(result: dict, attempt: int) -> float:
    retry_after = result.get("retry_after")
    if retry_after:
        try:
            return min(60.0, float(retry_after))
        except (TypeError, ValueError):
            pass
    return min(60.0, (2 ** attempt) + random.uniform(0, 1))


def _usage_of(payload: dict | None) -> dict:
    usage = (payload or {}).get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens", usage.get("cached_tokens", 0)) or 0
    return {
        "prompt_tokens": usage.get("prompt_tokens", 0) or 0,
        "completion_tokens": usage.get("completion_tokens", 0) or 0,
        "cached_tokens": cached,
    }


def _cost(model: str, usage: dict) -> float:
    price = common.PRICES.get(model)
    if not price:
        return 0.0
    cached = min(usage["cached_tokens"], usage["prompt_tokens"])
    uncached = max(0, usage["prompt_tokens"] - cached)
    return (
        uncached * price["input"]
        + cached * price["cached"]
        + usage["completion_tokens"] * price["output"]
    ) / 1_000_000


def _parse_result(result: dict) -> tuple[dict | None, str]:
    text = result.get("text") or ""
    if result.get("status") != 200:
        return None, ""
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None, text
    content = ""
    try:
        content = payload["choices"][0]["message"]["content"]
        json.loads(content)
    except (KeyError, IndexError, TypeError, json.JSONDecodeError):
        return payload, text
    return payload, text


def _append_usage(row: dict) -> None:
    path = common.out_dir() / "usage.jsonl"
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


async def _run_one(
    filing: dict,
    row: dict,
    body: dict,
    semaphore: asyncio.Semaphore,
    client,
    receipt: dict | None,
    feedback: str | None,
    usage_rows: list,
    verbose: bool,
) -> str:
    sha = row["source_sha256"]
    if successful(receipt) and not feedback:
        return "skipped"
    if feedback:
        messages = list(body["messages"])
        messages[-1] = {
            "role": "user",
            "content": messages[-1]["content"]
            + "\n\n## Feedback do validador (corrija e reenvie a resposta completa)\n"
            + feedback,
        }
        body = dict(body, messages=messages)
    request_hash = common.sha256_json(body)
    attempts = list((receipt or {}).get("attempts", []))
    entry = {
        "source_sha256": sha,
        "split": row["split"],
        "ruleset_id": row["ruleset_id"],
        "model": body["model"],
        "provider": body.get("provider"),
        "request_hash": request_hash,
        "updated_at": _now(),
        "attempts": attempts,
    }
    async with semaphore:
        for attempt in range(MAX_HTTP_RETRIES + 1):
            result = await asyncio.to_thread(client, body)
            payload, raw = _parse_result(result)
            usage = _usage_of(payload)
            record = {
                "n": len(attempts) + 1,
                # Per attempt, so a retry on another route keeps the earlier attempts' route.
                "model": body["model"],
                "provider": body.get("provider"),
                "started_at": result.get("started_at"),
                "finished_at": result.get("finished_at"),
                "http_status": result.get("status"),
                "parsed": payload is not None and bool(raw) and _valid_content(payload),
                "response_text": raw,
                "usage": usage,
                "error": result.get("error"),
            }
            attempts.append(record)
            entry["attempts"] = attempts
            common.write_json(receipts_dir() / f"{sha}.json", entry)
            if record["parsed"]:
                _append_usage(
                    {
                        "ts": _now(),
                        "source_sha256": sha,
                        "model": body["model"],
                        "split": row["split"],
                        "prompt_tokens": usage["prompt_tokens"],
                        "cached_tokens": usage["cached_tokens"],
                        "completion_tokens": usage["completion_tokens"],
                        "cost_usd": round(_cost(body["model"], usage), 6),
                    }
                )
                usage_rows.append(
                    {"model": body["model"], "usage": usage, "cost": _cost(body["model"], usage)}
                )
                return "ok"
            if _retryable(result) and attempt < MAX_HTTP_RETRIES:
                await asyncio.sleep(_sleep_for(result, attempt))
                continue
            break
    if verbose:
        print(f"error {sha[:12]}…: {attempts[-1].get('error') or 'invalid JSON'}")
    return "error"


def _valid_content(payload: dict) -> bool:
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return False
    try:
        parsed = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return False
    return isinstance(parsed, dict)


def pilot_selection(rows: list[dict], per_model: int) -> list[dict]:
    """N filings per generator model, spread over countries and categories."""
    groups: dict[tuple, list[dict]] = collections.defaultdict(list)
    for row in rows:
        groups[(row["generator_model"], row["country"], row["category"])].append(row)
    for values in groups.values():
        values.sort(key=lambda row: row["source_sha256"])
    picks: list[dict] = []
    for model in sorted({row["generator_model"] for row in rows}):
        keys = sorted(key for key in groups if key[0] == model)
        index = 0
        while len([pick for pick in picks if pick["generator_model"] == model]) < per_model:
            progressed = False
            for key in keys:
                values = groups[key]
                if index < len(values):
                    picks.append(values[index])
                    progressed = True
                if len([pick for pick in picks if pick["generator_model"] == model]) >= per_model:
                    break
            if not progressed:
                break
            index += 1
    return picks


def _load_rejected() -> dict[str, str]:
    path = common.out_dir() / "rejected.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    feedback = {}
    for item in payload.get("rejected", []):
        feedback[item["source_sha256"]] = "\n".join(f"- {error}" for error in item.get("errors", []))
    return feedback


async def _run(args) -> dict:
    rows = common.load_splits()
    selected = [
        row
        for row in rows.values()
        if (args.split is None or row["split"] == args.split)
    ]
    if args.pilot:
        selected = pilot_selection(selected, args.pilot)
        # preserve deterministic order for the dry run
        selected.sort(key=lambda row: (row["generator_model"], row["source_sha256"]))

    feedback_by_sha = _load_rejected() if args.retry_rejected else {}
    if args.retry_rejected:
        selected = [row for row in selected if row["source_sha256"] in feedback_by_sha]
        selected = [
            row
            for row in selected
            # count only completed responses; transport/402 failures do not use up retries
            if sum(
                1
                for attempt in (load_receipt(row["source_sha256"]) or {}).get("attempts", [])
                if attempt.get("http_status") == 200
            )
            < 1 + MAX_VALIDATION_RETRIES
        ]

    if getattr(args, "only", None):
        wanted = set(open(args.only, encoding="utf-8").read().split())
        selected = [row for row in selected if row["source_sha256"] in wanted]
    only = {row["source_sha256"] for row in selected}
    if args.limit:
        selected = selected[: args.limit]
        only = {row["source_sha256"] for row in selected}

    usage_rows: list[dict] = []
    counts = collections.Counter()
    client = args.client or http_client
    semaphore = asyncio.Semaphore(max(1, args.concurrency))
    tasks = []
    from .prompts import iter_requests

    for filing, row, body in iter_requests(split=args.split, only=only):
        body = apply_routing(body, args.model, args.provider)
        if args.dry_run:
            common.write_json(requests_dir() / f"{row['source_sha256']}.json", body)
            counts["request_file"] += 1
            continue
        receipt = load_receipt(row["source_sha256"])
        if successful(receipt) and not args.retry_rejected:
            counts["skipped"] += 1
            continue
        key = (body["model"], row["ruleset_id"])  # the routed model shares the cache prefix
        tasks.append(
            (
                key,
                lambda filing=filing, row=row, body=body, receipt=receipt: _run_one(
                    filing,
                    row,
                    body,
                    semaphore,
                    client,
                    receipt,
                    feedback_by_sha.get(row["source_sha256"]),
                    usage_rows,
                    args.verbose,
                ),
            )
        )
    if tasks:
        # Warm the provider prompt cache: one request per (model, ruleset) first,
        # then the rest, which share the cached instructions + ruleset prefix.
        first, rest, seen = [], [], set()
        for key, factory in tasks:
            (rest if key in seen else first).append(factory)
            seen.add(key)
        counts.update(await asyncio.gather(*(factory() for factory in first)))
        if rest:
            counts.update(await asyncio.gather(*(factory() for factory in rest)))

    summary = {
        "counts": dict(counts),
        "calls": len(usage_rows),
        "prompt_tokens": sum(item["usage"]["prompt_tokens"] for item in usage_rows),
        "cached_tokens": sum(item["usage"]["cached_tokens"] for item in usage_rows),
        "completion_tokens": sum(item["usage"]["completion_tokens"] for item in usage_rows),
        "cost_usd": sum(item["cost"] for item in usage_rows),
        "by_model": {},
    }
    for model in sorted({item["model"] for item in usage_rows}):
        subset = [item for item in usage_rows if item["model"] == model]
        summary["by_model"][model] = {
            "calls": len(subset),
            "cost_usd": round(sum(item["cost"] for item in subset), 6),
        }
    return summary


def print_summary(summary: dict) -> str:
    lines = [
        f"calls: {summary['calls']} (ok {summary['counts'].get('ok', 0)}, "
        f"error {summary['counts'].get('error', 0)}, "
        f"skipped {summary['counts'].get('skipped', 0)}, "
        f"request files {summary['counts'].get('request_file', 0)})",
        f"prompt tokens: {summary['prompt_tokens']:,} "
        f"(cached {summary['cached_tokens']:,})",
        f"completion tokens: {summary['completion_tokens']:,}",
        f"estimated cost: {common.fmt_usd(summary['cost_usd'])}",
    ]
    for model, info in summary["by_model"].items():
        lines.append(f"  {model}: {info['calls']} calls, {common.fmt_usd(info['cost_usd'])}")
    return "\n".join(lines)


def main(argv=None, client=None) -> int:
    parser = argparse.ArgumentParser(description="Generate the case annotations.")
    parser.add_argument("--pilot", type=int, help="N filings per generator model")
    parser.add_argument("--split", choices=["train", "validation", "test_oot"])
    parser.add_argument("--only", help="file with source_sha256 values to process")
    parser.add_argument("--limit", type=int, help="process at most N filings")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true", help="write request files only")
    parser.add_argument("--retry-rejected", action="store_true", help="resend validator rejections")
    parser.add_argument("--model", help="send every request as this model ID instead of the split row's")
    parser.add_argument("--provider", help="route every request to this OpenRouter provider only")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--inputs")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    if args.model and not args.provider:
        parser.error("--model needs --provider: OpenRouter would otherwise route a non-OpenAI model to OpenAI")
    if args.inputs:
        os.environ["CASEGEN_INPUTS"] = args.inputs
    if args.out:
        os.environ["CASEGEN_OUT"] = args.out
    if not args.dry_run and not os.environ.get("OPENROUTER_API_KEY") and client is None:
        raise SystemExit("OPENROUTER_API_KEY is not set; use --dry-run to only write requests")
    args.client = client
    summary = asyncio.run(_run(args))
    print(print_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
