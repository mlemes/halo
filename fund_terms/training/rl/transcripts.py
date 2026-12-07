# SPDX-License-Identifier: Apache-2.0
"""One identity for a full history: the ordered prompt messages plus the ordered final answers."""

import hashlib
import json


def _final_text(completion) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        return completion.get("content") or ""
    for message in reversed(list(completion or [])):
        if isinstance(message, dict) and message.get("role", "assistant") == "assistant":
            return message.get("content") or ""
    return ""


def transcript_hash(prompt, completions) -> str:
    """sha256 over the whole prompt (user turn, lookup call, tool reply) and the ordered final answers."""
    body = {"prompt": prompt, "finals": [_final_text(c) for c in completions or []]}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
