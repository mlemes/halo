"""Batch generation through OpenRouter's batch API (BYOK, OpenAI Responses).

Half the live price, results within the 24 h completion window.

    python3 -m casegen.batch submit --only LIST [--retry-rejected] [--chunk 40]
    python3 -m casegen.batch collect          # poll once, write receipts
    python3 -m casegen.batch wait             # poll every 10 min until done

Each finished request is stored as a normal receipt attempt, shaped like a
chat-completions response, so `validate` and `assemble` work unchanged.
State lives in out/batches.json. The key comes from OPENROUTER_API_KEY and is
never printed or written.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request

from . import common
from .prompts import iter_requests
from .run_generation import _load_rejected, _now, load_receipt, receipts_dir, successful

BATCHES_URL = "https://openrouter.ai/api/v1/batches"
# Batch prices per token: half the live rates.
PRICES = {
    "openai/gpt-6-luna": {"input": 0.05e-6, "cached": 0.005e-6, "output": 0.25e-6},
    "openai/gpt-6.1-terra": {"input": 0.5e-6, "cached": 0.025e-6, "output": 2.5e-6},
}
FEEDBACK_HEADER = "\n\n## Feedback do validador (corrija e reenvie a resposta completa)\n"


def _state_path():
    return common.out_dir() / "batches.json"


def _load_state() -> list[dict]:
    path = _state_path()
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def _save_state(state: list[dict]) -> None:
    common.write_json(_state_path(), state)


def _http(method: str, url: str, body: dict | None = None, timeout: float = 600.0) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = urllib.request.Request(url, data=data, method=method)
    request.add_header("Authorization", "Bearer " + os.environ["OPENROUTER_API_KEY"])
    request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        return {"error": f"HTTP {error.code}", "detail": error.read().decode("utf-8", "replace")[:500]}


def responses_body(chat_body: dict, feedback: str | None) -> dict:
    """Convert a chat-completions request body to a Responses request body."""
    messages = list(chat_body["messages"])
    if feedback:
        messages[-1] = {"role": "user", "content": messages[-1]["content"] + FEEDBACK_HEADER + feedback}
    return {
        "model": chat_body["model"] + ":batch",
        "input": messages,
        "max_output_tokens": chat_body.get("max_tokens", 20000),
        "text": {"format": {"type": "json_object"}},
        "reasoning": {"effort": "medium"},
        "prompt_cache_key": chat_body.get("prompt_cache_key"),
        "store": False,
    }


def submit(only_path: str, retry_rejected: bool, chunk: int) -> list[dict]:
    wanted = set(open(only_path, encoding="utf-8").read().split())
    feedback = _load_rejected() if retry_rejected else {}
    pending = {sha for state in _load_state() if state["status"] not in ("collected", "failed") for sha in state["custom_ids"]}
    groups: dict[str, list[dict]] = {}
    for _filing, row, body in iter_requests(only=wanted):
        sha = row["source_sha256"]
        if sha in pending:
            continue
        fb = feedback.get(sha)
        if successful(load_receipt(sha)) and not fb:
            continue
        groups.setdefault(row["generator_model"], []).append(
            {"custom_id": sha, "body": responses_body(body, fb)}
        )
    state = _load_state()
    created = []
    for model, requests in sorted(groups.items()):
        for start in range(0, len(requests), chunk):
            part = requests[start : start + chunk]
            payload = {
                "model": model + ":batch",
                "endpoint": "/v1/responses",
                "provider": {"only": ["openai"], "allow_fallbacks": False},
                "completion_window": "24h",
                "requests": part,
            }
            reply = _http("POST", BATCHES_URL, payload)
            if not reply.get("id"):
                print(f"submit failed for {model} chunk {start}: {reply.get('error')} {reply.get('detail', '')[:200]}")
                continue
            entry = {
                "batch_id": reply["id"],
                "model": model,
                "custom_ids": [item["custom_id"] for item in part],
                "retry": retry_rejected,
                "submitted_at": _now(),
                "status": reply.get("status", "validating"),
            }
            state.append(entry)
            created.append(entry)
            _save_state(state)
            print(f"submitted {reply['id']}: {model}, {len(part)} requests")
    return created


def _text_of(body: dict) -> str:
    parts = []
    for item in body.get("output") or []:
        if item.get("type") == "message":
            for content in item.get("content") or []:
                if content.get("type") == "output_text":
                    parts.append(content.get("text") or "")
    return "".join(parts)


def _store_result(entry: dict, result: dict) -> bool:
    sha = result.get("custom_id")
    response = result.get("response") or {}
    body = response.get("body") or {}
    status = response.get("status_code")
    text = _text_of(body)
    usage = body.get("usage") or {}
    usage_row = {
        "prompt_tokens": usage.get("input_tokens", 0) or 0,
        "completion_tokens": usage.get("output_tokens", 0) or 0,
        "cached_tokens": (usage.get("input_tokens_details") or {}).get("cached_tokens", 0) or 0,
    }
    try:
        parsed = isinstance(json.loads(text), dict)
    except (json.JSONDecodeError, TypeError):
        parsed = False
    chat_shaped = {
        "id": body.get("id"),
        "model": body.get("model"),
        "batch_id": entry["batch_id"],
        "choices": [{"message": {"role": "assistant", "content": text}}],
        "usage": {
            "prompt_tokens": usage_row["prompt_tokens"],
            "completion_tokens": usage_row["completion_tokens"],
            "prompt_tokens_details": {"cached_tokens": usage_row["cached_tokens"]},
        },
    }
    receipt = load_receipt(sha) or {}
    rows = common.load_splits()
    row = rows.get(sha, {})
    attempts = list(receipt.get("attempts", []))
    attempts.append(
        {
            "n": len(attempts) + 1,
            "started_at": entry["submitted_at"],
            "finished_at": _now(),
            "http_status": status,
            "parsed": status == 200 and parsed,
            "response_text": json.dumps(chat_shaped, ensure_ascii=False),
            "usage": usage_row,
            "error": None if status == 200 else str(result.get("error") or body.get("error"))[:500],
            "batch_id": entry["batch_id"],
        }
    )
    common.write_json(
        receipts_dir() / f"{sha}.json",
        {
            "source_sha256": sha,
            "split": row.get("split"),
            "ruleset_id": row.get("ruleset_id"),
            "model": entry["model"],
            "request_hash": receipt.get("request_hash"),
            "updated_at": _now(),
            "attempts": attempts,
        },
    )
    price = PRICES[entry["model"]]
    uncached = max(0, usage_row["prompt_tokens"] - usage_row["cached_tokens"])
    cost = uncached * price["input"] + usage_row["cached_tokens"] * price["cached"] + usage_row["completion_tokens"] * price["output"]
    with open(common.out_dir() / "usage.jsonl", "a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "ts": _now(),
                    "source_sha256": sha,
                    "model": entry["model"],
                    "split": row.get("split"),
                    "prompt_tokens": usage_row["prompt_tokens"],
                    "cached_tokens": usage_row["cached_tokens"],
                    "completion_tokens": usage_row["completion_tokens"],
                    "cost_usd": round(cost, 6),
                    "batch": True,
                }
            )
            + "\n"
        )
    return status == 200 and parsed


def collect() -> dict:
    state = _load_state()
    counts = {"open": 0, "collected": 0, "ok": 0, "bad": 0}
    for entry in state:
        if entry["status"] in ("collected", "failed"):
            continue
        reply = _http("GET", f"{BATCHES_URL}/{entry['batch_id']}")
        status = reply.get("status")
        if status == "completed":
            for result in reply.get("results") or []:
                if _store_result(entry, result):
                    counts["ok"] += 1
                else:
                    counts["bad"] += 1
            entry["status"] = "collected"
            counts["collected"] += 1
        elif status in ("failed", "expired", "cancelled"):
            entry["status"] = "failed"
            entry["error"] = str(reply.get("error"))[:500]
        else:
            entry["status"] = status or entry["status"]
            counts["open"] += 1
        _save_state(state)
    print(f"{_now()} batches open {counts['open']}, collected now {counts['collected']}, ok {counts['ok']}, bad {counts['bad']}")
    return counts


def wait(interval: int) -> None:
    while collect()["open"]:
        time.sleep(interval)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("submit")
    s.add_argument("--only", required=True)
    s.add_argument("--retry-rejected", action="store_true")
    s.add_argument("--chunk", type=int, default=40)
    sub.add_parser("collect")
    w = sub.add_parser("wait")
    w.add_argument("--interval", type=int, default=600)
    args = parser.parse_args(argv)
    if args.command == "submit":
        submit(args.only, args.retry_rejected, args.chunk)
    elif args.command == "collect":
        collect()
    else:
        wait(args.interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
