# Replaying the audited release

Each revision contains its own frozen draws, source edits and audit decisions. Use its own tools with the public checksums from this checkout. Use a different destination directory for each replay.

| Release | Revision | Rows |
|---|---|---|
| [Supervised](https://huggingface.co/datasets/gambitech/fund-terms-review-sft-audited-3486-public/tree/d24873421f6d22138022c5457c70f8746075cdf3) | `d24873421f6d22138022c5457c70f8746075cdf3` | 3,486 train and 300 validation |
| [Out of time](https://huggingface.co/datasets/gambitech/fund-terms-review-strict-oot-audited-300/tree/0a9ba98102d1c0938f2b56d72dae6a5c09f7688d) | `0a9ba98102d1c0938f2b56d72dae6a5c09f7688d` | 300 test |

Set `HALO` to the absolute path of the checkout. From the root of the downloaded revision, set `SOURCE` to the [pinned source root](../DATASET_PLAN.md#original-case-generation-inputs) and `DEST` to an empty output directory. Use Python 3.12. This command uses stored screening decisions and makes no remote model requests.

```bash
tools=$(mktemp -d)
cp -R audit/tools/. "$tools/"
cp "$HALO/fund_terms/dataset/audited/build_reference_test.py" "$tools/"
receipts=audit/receipts.jsonl
if test -f audit/public-replay.jsonl; then receipts=audit/public-replay.jsonl; fi
python3 "$tools/audited_release.py" "$SOURCE" "$receipts" audit/manifest.json "$DEST"
for path in "$DEST"/*.jsonl; do cmp "$path" "$(basename "$path")" || exit 1; done
```

The test uses its original decisions. For training, three request hashes for one source were recomputed after masking. The public replay preserves the original decisions and both request hashes. The original receipts remain separate.

The frozen generation procedure is [audit_draw.py](audit_draw.py), which selects the draw from the original release and the stored review receipts, and [build_reference_test.py](build_reference_test.py), which builds the 300-row reference test from the same inputs. [three-types-prompts.json](three-types-prompts.json) holds the release-specific prompt prefixes and [reference_edits.json](reference_edits.json) the edits. These are the tools, not the released receipts: a replay also needs the `audit/` directory of the downloaded revision.

The source files here mirror the supervised tool set. Keep the release-specific prompts and edits beside the corresponding tools. The supervised copy of `reference_edits.json` is empty. The test release contains twelve edits and must use its own copy. The conversion in [split_findings.py](split_findings.py) maps a legacy `conflict` to `regulatory_violation` when it cites provisions and to `internal_inconsistency` when it does not; its `replay` entry point needs the release's `three-types.lines`, which is not in this checkout. A clean reference is a benchmark judgment under supplied rules. Regulatory filing alone does not establish formal approval.

Use [the RL exporter](../../training/rl/AUDITED.md) only on the supervised training split. The test release stays separate until selection is complete.
