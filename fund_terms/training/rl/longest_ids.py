# SPDX-License-Identifier: Apache-2.0
"""The longest kept train cases that still fit the prompt cap, for a prompt-length memory test.

The RL pilot on eight frozen cases says nothing about memory, because the frozen list is a stratified sample and can
hold only short cases. This module picks the other end: of the train-split cases whose rendered prompt fits the cap,
the ``n`` with the most tokens, so `collect_rollouts.py --case-ids <ids>` and `modal_app.py --pilot` run the same
pipeline on the longest rows a real run can train on.

    python fund_terms/training/rl/longest_ids.py --cases train.jsonl \\
        --tokenizer /vol/checkpoints/v2-export --max-prompt-tokens 92160 --n 8 --out longest.txt

``--tokenizer`` is a model directory Halo can load, and the measurement is Halo's own (`build_groups.halo_measurer`):
the prompt alone, rendered as the offline-GRPO trainer renders it. The output file must not exist.
"""

import argparse
import sys
from pathlib import Path

import _paths  # noqa: F401
from build_groups import halo_measurer
from collect_rollouts import read_jsonl
from task_score import case_prompt


def longest_case_ids(cases: list[dict], prompt_tokens, cap: int, n: int) -> list[str]:
    """IDs of the ``n`` train cases with the largest prompt-token count at most ``cap``, longest first.

    ``prompt_tokens(messages) -> int`` is called with the one-message user prompt the collector sends, so the count is
    the same one the merge counts against the arms' ``max_prompt_length``. Cases outside the train split, cases over
    the cap and cases without an ``id`` are excluded; ties are broken by ID ascending, and fewer than ``n`` eligible
    cases return all of them."""
    eligible: list[tuple[int, str]] = []
    for case in cases:
        if case.get("split") != "train" or case.get("id") is None:
            continue
        tokens = prompt_tokens([{"role": "user", "content": case_prompt(case)}])
        if tokens > cap:
            continue
        eligible.append((tokens, str(case["id"])))
    eligible.sort(key=lambda item: (-item[0], item[1]))
    return [case_id for _, case_id in eligible[: max(0, n)]]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", required=True, help="the candidate cases JSONL (the dataset release's train.jsonl)")
    parser.add_argument("--tokenizer", required=True, help="HF model directory whose tokenizer renders the prompts")
    parser.add_argument("--max-prompt-tokens", type=int, required=True, help="the arms' max_prompt_length")
    parser.add_argument("--n", type=int, default=8, help="how many IDs to write")
    parser.add_argument("--out", required=True, help="the ID file to write; it must not exist yet")
    args = parser.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        print(f"longest_ids.py: {out} already exists; refusing to overwrite an ID list", file=sys.stderr)
        return 2
    measurer = halo_measurer(args.tokenizer)
    ids = longest_case_ids(
        read_jsonl(args.cases),
        lambda messages: measurer(messages, [])[0],
        args.max_prompt_tokens,
        args.n,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(f"{case_id}\n" for case_id in ids), encoding="utf-8")
    print(f"{len(ids)} IDs written to {out} (cap {args.max_prompt_tokens} prompt tokens)")
    return 0 if ids else 1


if __name__ == "__main__":
    raise SystemExit(main())
