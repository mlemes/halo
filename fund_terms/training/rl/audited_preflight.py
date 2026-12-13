"""Offline checks on the audited pair. No training or remote calls."""

from __future__ import annotations

# Import Halo and its accelerator stack only in the commands that need it.
# ruff: noqa: PLC0415
import argparse
import json
import os
import secrets
from collections import Counter
from itertools import permutations
from pathlib import Path

import yaml
from audited_wc import digest

CONFIG = Path(__file__).parent / "config"


def contrast(a_adv, b_adv, correct):
    """Prefer the largest change in gap at a fixed correct verdict. Keep index order on ties."""
    shift = [b - a for a, b in zip(a_adv, b_adv, strict=True)]
    pairs = permutations([i for i, ok in enumerate(correct) if ok], 2)
    best = max(((i, j, shift[i] - shift[j]) for i, j in pairs), key=lambda x: x[2], default=None)
    return best if best and best[2] >= 0.25 else None


def configs(checkpoint, data_dir, run_dir, n_groups):
    if not 48 <= n_groups <= 384 or n_groups % 48 or "v2-export" in str(checkpoint).lower():
        raise ValueError("expected complete blocks and a new audited SFT export")
    base = yaml.safe_load((CONFIG / "grpo_arm_a.yaml").read_text())
    base.update(
        model_name_or_path=str(checkpoint),
        seed=42,
        drop_degenerate_groups=False,
        dataloader_drop_last=False,
        test_size=None,
        save_steps=n_groups // 16,
    )
    return [
        dict(
            base,
            dataset=[str(Path(data_dir) / f"arm_{arm}.jsonl")],
            output_dir=str(Path(run_dir) / f"audited-{arm}"),
            run_name=f"audited-{arm}",
        )
        for arm in ("a", "b")
    ]


def config_digest(count):
    return digest(configs("checkpoint", "data", "runs", count))


def pilot_block(groups):
    """Select solely by prompt length, before looking at reward or completion length."""
    if not groups or len(groups) % 48:
        raise ValueError("pilot requires whole balanced blocks")
    start = max(range(len(groups)), key=lambda i: groups[i]["prompt_tokens"]) // 48 * 48
    return slice(start, start + 48)


def publish_pilot(out, arms, report):
    from audited_rl import _jsonl_digest
    from build_groups import publish_arms, resolve_generation

    block = pilot_block(report["groups"])
    selected = [rows[block] for rows in arms]
    sample = report["groups"][block]
    ids = [group["case_id"] for group in sample]
    coverage = {
        country: dict(Counter(g["verdict"] for g in sample if g["country"] == country)) for country in ("BR", "US")
    }
    if any(len(cell) != 3 or set(cell.values()) != {8} for cell in coverage.values()):
        raise ValueError("pilot block must contain 8 prompts per country and verdict")
    pilot = {k: v for k, v in report.items() if k not in ("generation", "policy_counts", "prompts_sha256")}
    pilot.update(
        kept=48,
        groups=sample,
        case_ids=ids,
        coverage=coverage,
        parent=report["generation"],
        pilot_block=block.start // 48 + 1,
        prompts_sha256=_jsonl_digest(
            {"case_id": i, "prompt": r["prompt"]} for i, r in zip(ids, selected[0], strict=True)
        ),
        unequal_reward_groups={},
        paired_sha256={},
    )
    for arm, rows in zip(("arm_a", "arm_b"), selected, strict=True):
        pilot["unequal_reward_groups"][arm] = sum(len(set(row["rewards"])) > 1 for row in rows)
        pilot["paired_sha256"][arm] = _jsonl_digest({k: v for k, v in row.items() if k != "rewards"} for row in rows)
    if publish_arms(out, selected[0], selected[1], pilot, group_size=4):
        raise ValueError("could not publish pilot")
    directory, generation = resolve_generation(out)
    return directory, generation, json.loads((directory / "report.json").read_text())


def memory_covered(pilot, planned, reloads):
    """A pilot is reusable only when each token dimension and checkpoint check is covered."""

    def envelope(report):
        return (
            max(g["prompt_tokens"] for g in report["groups"]),
            max(max(g["completion_tokens"]) for g in report["groups"]),
        )

    return (
        pilot["export_digest"] == planned["export_digest"]
        and all(reloads.get(arm) is True for arm in ("a", "b"))
        and all(x >= y for x, y in zip(envelope(pilot), envelope(planned), strict=True))
        and max(g["prompt_tokens"] + max(g["completion_tokens"]) for g in pilot["groups"])
        >= max(g["prompt_tokens"] + max(g["completion_tokens"]) for g in planned["groups"])
    )


def rendered_order(rows, report, config, tokenizer, eos, *, group_size=4):
    from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_rows
    from scripts.training.grpo.offline import render_offline_grpo_row

    ids, identities = [], []
    for i, (row, group) in enumerate(zip(rows, report["groups"], strict=True)):
        rendered = render_offline_grpo_row(row.copy(), tokenizer, None, None)
        tokens = tokenize_offline_grpo_rows(
            {k: [v] for k, v in rendered.items()},
            [i],
            processing_class=tokenizer,
            max_prompt_length=None,
            max_completion_length=None,
            advantage_method=config["advantage_method"],
            best_completion_emphasis=1.0,
            drop_degenerate_groups=config["drop_degenerate_groups"],
            eos_token_ids=eos,
        )
        if (
            [len(x) for x in tokens["prompt_input_ids"]] != [group["prompt_tokens"]] * group_size
            or [len(x) for x in tokens["completion_input_ids"]] != group["completion_tokens"]
            or max(group["completion_tokens"]) > config["max_completion_length"]
            or group["prompt_tokens"] > config["max_prompt_length"]
        ):
            raise ValueError("dropped group or changed token lengths")
        ids.extend(tokens["group_id"])
        identities.extend((group["case_id"], j, digest(ids_)) for j, ids_ in enumerate(tokens["completion_input_ids"]))
    return sampler_digest(ids, identities, config, group_size=group_size)


def sampler_digest(ids, identities, config, *, group_size=4):
    from halo.trainers.grpo.offline.group_sampler import MultiGroupSampler

    n_groups = len(set(ids))
    order = [list(MultiGroupSampler(ids, rank, 8, seed=config["seed"])) for rank in range(8)]
    if sorted(i for rank in order for i in rank) != list(range(len(ids))) or any(
        len(rank) != n_groups * group_size // 8 or len(rank) % 8 for rank in order
    ):
        raise ValueError("incomplete rank or update")
    return digest([[identities[i] for i in rank] for rank in order])


def diagnostics(cases, arm_a, arm_b, blind_secret, groups):
    from audited_score import policy_reward, task_score

    from halo.trainers.grpo.objective.advantages import compute_group_advantages

    counts, changed, active = Counter(), Counter(), [Counter(), Counter()]
    positives, unsupported = [0, 0], [0, 0]
    candidates = {"BR": [], "US": []}
    for case, a, b, group in zip(cases, arm_a, arm_b, groups, strict=True):
        gold = json.loads(case["messages"][1]["content"])
        country = case["country"]
        cell = country + "/" + gold["overall"]
        counts[cell] += 1
        prompt = case["messages"][0]["content"]
        answers = [answer[0]["content"] for answer in a["completions"]]
        scores = [task_score(prompt, gold, answer) for answer in answers]
        if group["case_id"] != case["id"] or len(group["scores"]) != 4:
            raise ValueError("invalid group identity")
        for score, stored, ra, rb, answer in zip(
            scores, group["scores"], a["rewards"], b["rewards"], answers, strict=True
        ):
            flags = stored["flags"]
            if (
                (flags is None) != (not answer.strip())
                or ra != score["reward"]
                or rb != (policy_reward(ra, flags) if flags is not None else 0.0)
            ):
                raise ValueError("paired rewards differ from recomputed scores")
        adv = [compute_group_advantages(row["rewards"], "z_norm", 1.0) for row in (a, b)]
        for arm, values in enumerate(adv):
            active[arm][cell] += int(any(values))
            if gold["findings"]:
                for value, score in zip(values, scores, strict=True):
                    positives[arm] += int(value > 0)
                    unsupported[arm] += int(value > 0 and score["M"] == 0)
        changed[cell] += int(any(abs(x - y) > 1e-8 for x, y in zip(*adv, strict=True)))
        pair = contrast(adv[0], adv[1], [s["correct"] for s in scores])
        if pair:
            i, j, _ = pair
            key = digest([42, case["id"]])
            preferred = int(digest([blind_secret, case["id"]]), 16) % 2
            options = [answers[i], answers[j]]
            if preferred:
                options.reverse()
            item = {"id": key, "country": country, "prompt": prompt, "answers": options}
            candidates[country].append((key, item, preferred))
    if len(counts) != 6 or set(counts.values()) != {len(cases) // 6}:
        raise ValueError("country or verdict coverage changed")
    report = {
        "groups": counts,
        "active_groups": active,
        "changed_groups": changed,
        "positive_on_defects": positives,
        "positive_without_matched_evidence": unsupported,
        "contrasts": {k: len(v) for k, v in candidates.items()},
    }
    sample = [row for items in candidates.values() for row in sorted(items)[:16]]
    return report, [item for _, item, _ in sample], {key: side for key, _, side in sample}


def review_passed(items, expected, votes):
    """Votes are keyed by anonymous pair ID. 0/1 selects an answer and -1 is a tie."""
    if len(items) != 32 or set(votes) != set(expected) or {row["id"] for row in items} != set(expected):
        raise ValueError("need 32 distinct reviewed contrasts")
    if any(type(v) is not int or v not in (-1, 0, 1) for v in votes.values()):
        raise ValueError("invalid vote")
    wins = Counter(row["country"] for row in items if votes[row["id"]] == expected[row["id"]])
    return sum(wins.values()) >= 24 and min(wins["BR"], wins["US"]) >= 11


def main():
    from audited_rl import DEFAULT_POOL, _checkpoint, _parse_jsonl, _write_jsonl, load_pool, reward_spec
    from audited_wc import validate_identity
    from build_groups import resolve_generation
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    from halo.data.turn_markers import resolve_eos_token_ids

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--blocks", type=int, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--blind-key", type=Path, required=True, help="Private local file shared between review passes"
    )
    parser.add_argument("--make-pilot", type=Path, help="Extract the balanced block containing the longest prompt")
    parser.add_argument("--pilot-data", type=Path)
    parser.add_argument("--reloads", type=Path)
    parser.add_argument(
        "--memory-check",
        type=Path,
        help="Separate memory rehearsal receipt if the pilot does not cover the final pair",
    )
    parser.add_argument("--votes", type=Path, help="Optional JSON object of blind review votes")
    args = parser.parse_args()
    directory, generation = resolve_generation(args.data.resolve())
    report = json.loads((directory / "report.json").read_text())
    if report.get("verified") is not True or report["reward"] != reward_spec() or report["generation"] != generation:
        raise ValueError("unverified generation or scoring code changed")
    validate_identity(report["policy"])
    cases = load_pool(args.train, DEFAULT_POOL, args.blocks)
    if report["revision"] != args.revision or report["case_ids"] != [case["id"] for case in cases]:
        raise ValueError("checkpoint revision or frozen prefix differs")
    _checkpoint(report["model"], args.revision, args.model_dir, report["export_digest"])
    arms = [_parse_jsonl(directory / f"arm_{arm}.jsonl")[0] for arm in ("a", "b")]
    for case, a, b in zip(cases, *arms, strict=True):
        if (
            a["prompt"] != case["messages"][:1]
            or a["prompt"] != b["prompt"]
            or a["completions"] != b["completions"]
            or len(a["completions"]) != 4
        ):
            raise ValueError("paired training data differs from the pinned inputs")
    if args.make_pilot:
        if args.make_pilot.resolve() == args.data.resolve():
            raise ValueError("pilot needs a separate output")
        block = pilot_block(report["groups"])
        directory, generation, report = publish_pilot(args.make_pilot, arms, report)
        cases = cases[block]
        arms = [rows[block] for rows in arms]
    drafts = configs(args.model_dir.resolve(), directory, args.out.resolve(), len(cases))
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    try:
        generation_config = GenerationConfig.from_pretrained(args.model_dir, local_files_only=True)
    except OSError:
        generation_config = None
    eos = resolve_eos_token_ids(
        tokenizer, AutoConfig.from_pretrained(args.model_dir, local_files_only=True), generation_config
    )
    orders = [rendered_order(rows, report, cfg, tokenizer, eos) for rows, cfg in zip(arms, drafts, strict=True)]
    if orders[0] != orders[1]:
        raise ValueError("unmatched sampler orders")
    if not args.blind_key.exists() and not args.votes:
        with os.fdopen(os.open(args.blind_key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
            f.write(secrets.token_hex(32))
    secret = args.blind_key.read_text()
    if len(secret) != 64:
        raise ValueError("invalid blind key")
    result, items, key = diagnostics(cases, arms[0], arms[1], secret, report["groups"])
    result["pilot_covers_memory"] = False
    if args.pilot_data and args.reloads:
        directory_pilot, pilot_id = resolve_generation(args.pilot_data)
        pilot = json.loads((directory_pilot / "report.json").read_text())
        checks = json.loads(args.reloads.read_text())
        if (
            checks["generation"] != pilot_id
            or pilot["reward"] != report["reward"]
            or pilot["kept"] != 48
            or pilot.get("parent") != generation
            or checks.get("config_sha256") != config_digest(48)
        ):
            raise ValueError("incompatible pilot")
        result["pilot_covers_memory"] = memory_covered(pilot, report, checks["reloaded"])
    result.update(
        generation=generation,
        config_sha256=config_digest(len(cases)),
        sampler_sha256=orders[0],
        updates_per_arm=len(cases) // 16,
        review_passed=None,
        pilot_only=len(cases) < 192,
    )
    result["memory_verified"] = result["pilot_covers_memory"]
    if args.memory_check:
        memory = json.loads(args.memory_check.read_text())
        if memory["generation"] != generation or memory["config_sha256"] != config_digest(len(cases)):
            raise ValueError("memory check pinned to another pair")
        result["memory_verified"] = memory["longest_passed"] is True and memory["reloaded"] is True
    if args.votes:
        result["review_passed"] = review_passed(items, key, json.loads(args.votes.read_text()))
    args.out.mkdir(parents=True, exist_ok=False)
    _write_jsonl(args.out / "blind.jsonl", items)
    for arm, draft in zip(("a", "b"), drafts, strict=True):
        (args.out / f"draft_{arm}.yaml").write_text(yaml.safe_dump(draft, sort_keys=False))
    (args.out / "checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))  # noqa: T201


if __name__ == "__main__":
    main()
