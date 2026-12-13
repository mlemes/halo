# SPDX-License-Identifier: Apache-2.0
"""Collect a group of completions per case, from an OpenAI-compatible server.

One turn per case: the SFT/eval prompt goes to the server unchanged, `group_size` answers are sampled with the same
sampling settings, and the final answer's JSON is what the reward scores. Nothing is served with a tool schema, and no
tool call is forced or answered here.
"""

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import _paths  # noqa: F401
import httpx

from task_score import case_gold, case_prompt

STRATA = ("clean", "conflict", "missing_evidence")

# The served template renders <think> when thinking is on; finals are scored on the answer alone, and a
# reasoning trace returned here would be dropped on the floor, so every request asks for it off explicitly.
THINKING_KWARGS = {"enable_thinking": False}


def _sha256(text: str) -> str:
    """The digest the manifest records for a prompt."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class ManifestMismatch(RuntimeError):
    """An existing output was collected with different cases or settings, so resuming it would mix runs."""


def stratum(case: dict) -> str:
    """A case's bucket: no gold finding, some missing evidence, or only conflicts."""
    findings = case_gold(case).get("findings") or []
    if not findings:
        return "clean"
    if any(finding.get("type") == "insufficient_information" for finding in findings):
        return "missing_evidence"
    return "conflict"


def select_cases(cases: list[dict], n: int, seed: int) -> list[dict]:
    """``n`` training cases, split as evenly as the strata allow: a short stratum yields its share
    to the others, one case at a time, in STRATA order."""
    pools: dict[str, list[dict]] = {name: [] for name in STRATA}
    for case in cases:
        if case.get("split") == "train":
            pools[stratum(case)].append(case)
    rng = random.Random(seed)
    for name in STRATA:
        rng.shuffle(pools[name])
    n = max(0, n)
    share, remainder = divmod(n, len(STRATA))
    take = [min(share + (1 if index < remainder else 0), len(pools[name])) for index, name in enumerate(STRATA)]
    missing = n - sum(take)
    while missing > 0:
        progressed = False
        for index, name in enumerate(STRATA):
            if missing == 0:
                break
            if take[index] < len(pools[name]):
                take[index] += 1
                missing -= 1
                progressed = True
        if not progressed:
            break
    return [case for index, name in enumerate(STRATA) for case in pools[name][: take[index]]]


def select_frozen_cases(cases: list[dict], path: Path, n: int) -> tuple[list[dict], str]:
    """Validate every listed ID and return the ordered prefix and the digest of the list bytes."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read --case-ids {path}: {exc.strerror}") from exc
    case_ids = raw.decode("utf-8").splitlines()
    requested = set()
    for line, case_id in enumerate(case_ids, start=1):
        if not case_id.strip():
            raise ValueError(f"--case-ids {path} has a blank ID at line {line}")
        if case_id in requested:
            raise ValueError(f"--case-ids {path} has a duplicate ID {case_id!r}")
        requested.add(case_id)
    if not 1 <= n <= len(case_ids):
        raise ValueError(f"--n-cases must be positive and at most the list length ({len(case_ids)}), got {n}")

    by_id = {}
    for case in cases:
        case_id = case.get("id")
        if case_id in requested:
            if case_id in by_id:
                raise ValueError(f"ambiguous case ID {case_id!r} appears more than once in --cases")
            by_id[case_id] = case
    for case_id in case_ids:
        if case_id not in by_id:
            raise ValueError(f"unknown case ID {case_id!r} in --case-ids")
        if by_id[case_id].get("split") != "train":
            raise ValueError(f"case ID {case_id!r} does not belong to the train split")
    return [by_id[case_id] for case_id in case_ids[:n]], hashlib.sha256(raw).hexdigest()


def read_jsonl(path) -> list[dict]:
    """Every non-blank line of a JSONL file, parsed."""
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _chat_url(client) -> str:
    """The completions endpoint, from the client's base URL (an OpenAI root such as ``.../v1``)."""
    base = str(getattr(client, "base_url", "") or "").rstrip("/")
    return base + "/chat/completions" if base else "chat/completions"


def _body(client, payload: dict) -> dict:
    response = client.post(_chat_url(client), json=payload)
    response.raise_for_status()
    return response.json()


def _served_message(reply: dict, case_id: str, turn: str) -> dict:
    """The served message, refusing one that carries reasoning: the training render would drop it."""
    message = reply["choices"][0]["message"]
    for key in ("reasoning", "reasoning_content"):
        if message.get(key):
            raise RuntimeError(
                f"case {case_id}: the {turn} turn returned {key}, so served and trained histories differ"
            )
    return message


def file_sha256(path) -> str:
    """The digest of a file's bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def export_digest(path) -> str:
    """An identity of a model directory, so a revision string is tied to the files actually served: the relative
    path, size and streamed sha256 of every file, weight shards and tokenizer files included (a hub download cache,
    ``.cache``, is not part of the export). An index (``model.safetensors.index.json``) that names a shard the
    directory lacks is refused."""
    root = Path(path)
    for index in sorted(root.glob("*.safetensors.index.json")):
        weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map") or {}
        for shard in sorted(set(weight_map.values())):
            if not (root / shard).is_file():
                raise FileNotFoundError(f"{index.name} names {shard}, which {root} does not contain")
    digest = hashlib.sha256()
    for file in sorted(item for item in root.rglob("*") if item.is_file() and ".cache" not in item.relative_to(root).parts):
        digest.update(f"{file.relative_to(root)}\0{file.stat().st_size}\0{file_sha256(file)}\0".encode())
    return digest.hexdigest()


def check_export(recorded, path) -> None:
    """Refuse a directory whose digest is not the one a manifest or group report recorded."""
    if not recorded:
        raise ManifestMismatch("the records carry no export digest: collect with --model-dir to bind the export")
    actual = export_digest(path)
    if actual != recorded:
        raise ManifestMismatch(f"export digest of {path} is {actual}, not the recorded {recorded}")


def rollouts_digest(path) -> str:
    """The digest of what a rollouts file says: every row's case, prompt and completions, ordered by case ID, so
    file order and extra keys do not matter but an edited completion does."""
    rows = sorted(
        (
            json.dumps(
                {"case_id": row.get("case_id"), "prompt": row.get("prompt"), "completions": row.get("completions")},
                sort_keys=True,
                ensure_ascii=False,
            )
            for row in read_jsonl(path)
        )
    )
    digest = hashlib.sha256()
    for row in rows:
        digest.update(hashlib.sha256(row.encode("utf-8")).digest())
    return digest.hexdigest()


# Written after the rows are, so a resume's check ignores them.
MUTABLE_MANIFEST_KEYS = ("rollouts_sha256", "rollouts_rows")


def _record_rollouts(manifest_path: Path, manifest: dict, out_path: Path) -> None:
    """Record the content digest of the rollouts file beside the settings the manifest is bound to."""
    manifest = {**manifest, "rollouts_sha256": rollouts_digest(out_path), "rollouts_rows": len(read_jsonl(out_path))}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _manifest(selected: list[dict], **settings) -> dict:
    """What a resume is bound to: the selected cases, their prompts, and every sampling setting."""
    return {
        "case_ids": [case.get("id") for case in selected],
        "prompt_sha256": {case.get("id"): _sha256(case_prompt(case)) for case in selected},
        **settings,
    }


def _check_manifest(path: Path, manifest: dict, out_exists: bool) -> None:
    """Refuse to append to an output whose run cannot be shown to be this one."""
    if not path.exists():
        if out_exists:
            raise ManifestMismatch(f"{path}: it does not exist, so the output cannot belong to this run")
        return
    recorded = json.loads(path.read_text(encoding="utf-8"))
    differing = sorted(
        key
        for key in set(recorded) | set(manifest)
        if key not in MUTABLE_MANIFEST_KEYS and recorded.get(key) != manifest.get(key)
    )
    if differing:
        raise ManifestMismatch(f"{path}: resume differs from the collected run in {', '.join(differing)}")


def _verify_existing_rows(manifest_path: Path, out_path: Path) -> None:
    """Before a resume appends to ``out_path`` (and the run's end rewrites ``rollouts_sha256``), check the rows already
    there against the digest the last finished run recorded: an edited or truncated file is refused, not blessed.
    The recorded digest is then dropped while the run is in progress, so a process killed mid-run (rows past the
    digest) leaves a manifest without one; the rows of an interrupted run cannot be verified, and the next run's end
    records their digest."""
    recorded = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest = recorded.get("rollouts_sha256")
    if digest and out_path.exists():
        now = rollouts_digest(out_path)
        if now != digest:
            raise ManifestMismatch(
                f"{out_path}: its rows hash to {now}, not the manifest's rollouts_sha256 {digest}: edited since the "
                "last run; restore the file or collect into a new output"
            )
    if any(key in recorded for key in MUTABLE_MANIFEST_KEYS):
        pending = {key: value for key, value in recorded.items() if key not in MUTABLE_MANIFEST_KEYS}
        manifest_path.write_text(json.dumps(pending, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def collect_prompt(
    client,
    case_id: str,
    prompt: list[dict],
    *,
    model: str,
    group_size: int = 4,
    temperature: float = 1.0,
    max_tokens: int = 6144,
    top_p: float = 1.0,
    seeds: tuple[int, ...] | None = None,
    revision: str | None = None,
) -> dict:
    """Sample the one user turn once per request. Seeded calls require a complete, identified response."""
    if seeds is not None and (len(seeds) != group_size or any(type(seed) is not int for seed in seeds) or not revision):
        raise ValueError("seeded collection requires one integer seed per response and a checkpoint revision")
    completions, finish_reasons, usage = [], [], []
    for index in range(group_size):
        payload = {
            "model": model,
            "messages": [dict(prompt[0])],
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "n": 1,
            "chat_template_kwargs": dict(THINKING_KWARGS),
        }
        if seeds is not None:
            payload["seed"] = seeds[index]
        sampled = _body(client, payload)
        if seeds is not None:
            if not isinstance(sampled, dict):
                raise ValueError(f"case {case_id}, seed {seeds[index]}: expected a response object")
            if (
                sampled.get("model") != model
                or sampled.get("revision", revision) != revision
                or ("seed" in sampled and (type(sampled["seed"]) is not int or sampled["seed"] != seeds[index]))
            ):
                raise ValueError(f"case {case_id}, seed {seeds[index]}: response model, revision or seed mismatch")
            choices = sampled.get("choices")
            if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
                raise ValueError(f"case {case_id}, seed {seeds[index]}: expected exactly one choice")
            if not isinstance(choices[0].get("message"), dict):
                raise ValueError(f"case {case_id}, seed {seeds[index]}: expected an assistant message")
        sampled_message = _served_message(sampled, case_id, "final")
        finish = sampled["choices"][0].get("finish_reason")
        completion = sampled_message.get("content")
        if seeds is None:
            completion = completion or ""
        elif (
            finish != "stop"
            or not isinstance(completion, str)
            or sampled_message.get("role") != "assistant"
            or any(sampled_message.get(key) for key in ("tool_calls", "function_call", "refusal"))
        ):
            raise ValueError(f"case {case_id}, seed {seeds[index]}: expected a complete assistant text, got finish {finish!r}")
        if "<think>" in completion:
            raise RuntimeError(f"case {case_id}: the final turn returned an inline <think> block")
        completions.append(completion)
        finish_reasons.append(finish)
        usage.append(sampled.get("usage"))
    row = {
        "case_id": case_id,
        "prompt": prompt,
        "completions": completions,
        "finish_reasons": finish_reasons,
        "model": model,
        "chat_template_kwargs": dict(THINKING_KWARGS),
    }
    if seeds is not None:
        row.update(seeds=list(seeds), revision=revision)
    if any(entry is not None for entry in usage):
        row["usage"] = usage
    return row


def collect_case(
    client,
    case: dict,
    *,
    model: str,
    group_size: int = 4,
    temperature: float = 1.0,
    max_tokens: int = 6144,
    top_p: float = 1.0,
) -> dict:
    """Collect a legacy case with its historical stratum metadata."""
    row = collect_prompt(
        client,
        case.get("id"),
        [{"role": "user", "content": case_prompt(case)}],
        model=model,
        group_size=group_size,
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=top_p,
    )
    return {"case_id": row.pop("case_id"), "stratum": stratum(case), **row}


def run(
    cases_path,
    out_path,
    *,
    base_url: str,
    model: str,
    n_cases: int,
    seed: int,
    group_size: int = 4,
    api_key: str | None = None,
    client=None,
    temperature: float = 1.0,
    top_p: float = 1.0,
    max_tokens: int = 6144,
    timeout: float = 3600.0,
    revision: str = "",
    model_dir: str | None = None,
    cases_sha256: str | None = None,
    case_ids: str | Path | None = None,
) -> dict:
    """Collect the selected cases, resuming over an existing output; a failed case is recorded, not fatal.

    ``revision`` (the immutable id of the served checkpoint) is required, and ``model_dir`` binds it to the files
    mounted: their digest goes in the manifest. ``cases_sha256`` pins the case file; the manifest records the
    file's digest whether it is given or not, and ``build_groups.py merge`` checks it again.
    ``case_ids`` selects a prefix of an ordered list of train IDs and binds the entire file to the manifest.

    The first run writes ``<out>.manifest.json`` with the selected cases and every setting, and a resume
    refuses an output whose manifest differs from this run's.
    """
    if not str(revision).strip():
        raise ValueError("revision is required: pass the immutable checkpoint id of the model being served")
    actual_cases = file_sha256(cases_path)
    if cases_sha256 and cases_sha256 != actual_cases:
        raise ValueError(f"{cases_path} hashes to {actual_cases}, not the pinned {cases_sha256}")
    cases = read_jsonl(cases_path)
    case_ids_sha256 = None
    if case_ids is None:
        selected = select_cases(cases, n_cases, seed)
    else:
        selected, case_ids_sha256 = select_frozen_cases(cases, Path(case_ids), n_cases)
    del cases
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(f"{out_path}.manifest.json")
    manifest = _manifest(
        selected,
        model=model,
        revision=revision,
        export_digest=export_digest(model_dir) if model_dir else None,
        cases_sha256=actual_cases,
        seed=seed,
        n_cases=n_cases,
        group_size=group_size,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        chat_template_kwargs=dict(THINKING_KWARGS),
    )
    if case_ids_sha256 is not None:
        manifest["case_ids_sha256"] = case_ids_sha256
    _check_manifest(manifest_path, manifest, out_path.exists())
    if not manifest_path.exists():
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        _verify_existing_rows(manifest_path, out_path)
    done = {row.get("case_id") for row in read_jsonl(out_path)} if out_path.exists() else set()
    done_before = sum(1 for case in selected if case.get("id") in done)
    errors_path = Path(f"{out_path}.errors.jsonl")
    own_client = client is None
    if own_client:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
        client = httpx.Client(base_url=base_url, timeout=timeout, headers=headers)
    written = failed = 0
    errors = None
    try:
        with out_path.open("a", encoding="utf-8") as out:
            for case in selected:
                if case.get("id") in done:
                    continue
                try:
                    result = collect_case(
                        client,
                        case,
                        model=model,
                        group_size=group_size,
                        temperature=temperature,
                        top_p=top_p,
                        max_tokens=max_tokens,
                    )
                except Exception as exc:  # noqa: BLE001 - one bad case must not end the batch
                    if errors is None:
                        errors = errors_path.open("a", encoding="utf-8")
                    errors.write(json.dumps({"case_id": case.get("id"), "error": str(exc)}, ensure_ascii=False) + "\n")
                    errors.flush()
                    failed += 1
                    continue
                out.write(json.dumps(result, ensure_ascii=False) + "\n")
                out.flush()
                written += 1
    finally:
        if errors is not None:
            errors.close()
        if own_client:
            client.close()
        if out_path.exists():
            _record_rollouts(manifest_path, manifest, out_path)
    return {"selected": len(selected), "done_before": done_before, "written": written, "failed": failed}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True, help="candidate cases JSONL")
    parser.add_argument("--case-ids", type=Path, metavar="PATH", help="ordered UTF-8 file with one train case ID per line")
    parser.add_argument("--out", required=True, help="rollouts JSONL, appended to")
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible root, for example http://host/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--n-cases", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=6144)
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--revision", required=True, help="immutable id of the served checkpoint, recorded in the manifest")
    parser.add_argument("--model-dir", help="the served model directory; its digest is recorded beside --revision")
    parser.add_argument("--cases-sha256", help="expected sha256 of --cases (the pinned train file)")
    parser.add_argument("--api-key-env", help="environment variable holding the bearer token")
    args = parser.parse_args(argv)
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
    client = httpx.Client(base_url=args.base_url, timeout=args.timeout, headers=headers)
    try:
        try:
            result = run(
                args.cases,
                args.out,
                base_url=args.base_url,
                model=args.model,
                n_cases=args.n_cases,
                seed=args.seed,
                group_size=args.group_size,
                api_key=api_key,
                client=client,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
                revision=args.revision,
                model_dir=args.model_dir,
                cases_sha256=args.cases_sha256,
                case_ids=args.case_ids,
            )
        except (ManifestMismatch, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    finally:
        client.close()
    print(json.dumps(result))
    if result["written"] + result["done_before"] == 0:
        print(
            f"error: no usable group in {args.out}: {result['selected']} selected, {result['failed']} failed",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
