# Replaying the audited release

Each dataset revision contains a complete offline replay in its `audit/` directory. Use a different destination directory for each replay.

| Release | Revision | Rows |
|---|---|---|
| [Supervised](https://huggingface.co/datasets/gambitech/fund-terms-review-sft-audited-3486/tree/73f53b42554826c7451a8137bd59b792b331b747) | `73f53b42554826c7451a8137bd59b792b331b747` | 3,486 train and 300 validation |
| [Out of time](https://huggingface.co/datasets/gambitech/fund-terms-review-strict-oot-audited-300/tree/0a9ba98102d1c0938f2b56d72dae6a5c09f7688d) | `0a9ba98102d1c0938f2b56d72dae6a5c09f7688d` | 300 test |

From the root of the downloaded revision, set `SOURCE` to the original four-file release and `DEST` to an empty output directory. Use Python 3.12. This command uses stored screening decisions and makes no remote model requests.

```bash
python3 audit/tools/audited_release.py "$SOURCE" audit/receipts.jsonl audit/manifest.json "$DEST"
for path in "$DEST"/*.jsonl; do cmp "$path" "$(basename "$path")" || exit 1; done
```

The source files here mirror the supervised tool set. Keep the release-specific prompts and edits beside the corresponding tools. The supervised release has an empty `reference_edits.json`. The test release contains twelve edits and must use its own copy. A clean reference is a benchmark judgment under supplied rules. Regulatory filing alone does not establish formal approval.

Use [the RL exporter](../../training/rl/AUDITED.md) only on the supervised training split. The test release stays separate until selection is complete.
