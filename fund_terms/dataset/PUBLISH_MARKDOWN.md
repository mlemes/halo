# Publish the sealed Fund Terms Markdown edition

Run from the repository root on the host that has the promoted edition.
Python 3.11 or later and an existing Hugging Face credential with write access
to the private dataset are required for publication. The local steps work
offline.

```bash
module=candidates/ft-hf-fund-terms-review-br/dataset
python3 -m venv .venv-fund-terms-publish
py=.venv-fund-terms-publish/bin/python
"$py" -m pip install 'pyarrow==24.0.0' 'huggingface_hub==1.14.0'
PYTHONDONTWRITEBYTECODE=1 "$py" -m unittest discover -s "$module" -p test_publish_markdown.py
```

Set the eight host variables below to the promoted edition’s actual locations
and recorded SHA-256 pins. Copy the two hashes from the promotion record.
`ACTIVE` contains `status.json` and `filings/`. `QA_SEAL` is the audit’s
`qa-report.status.sha256` file naming `status.json`. `PACKAGE` names a new
local output directory.

```bash
set -euo pipefail
args=(
  --active "${ACTIVE:?}"
  --br-manifest "${BR_MANIFEST:?}"
  --us-manifest "${US_MANIFEST:?}"
  --qa "${QA_REPORT:?}"
  --qa-seal "${QA_SEAL:?}"
  --expect-status-sha256 "${STATUS_SHA:?}"
  --expect-qa-sha256 "${QA_SHA:?}"
  --package "${PACKAGE:?}"
)
"$py" "$module/publish_markdown.py" pack "${args[@]}"
"$py" "$module/publish_markdown.py" verify "${args[@]}"
"$py" "$module/publish_markdown.py" check-regulatory
"$py" "$module/publish_markdown.py" publish "${args[@]}"
```

The default check requires eight categories of 125 sources per country and
462 accepted BR plus 1,000 accepted US, leaving 538 held BR. For a different
approved count, add `--expect-counts /path/to/approved-counts.json` to `args`.
The JSON has `BR` and `US` keys. Each value has an integer `ready` and a
`categories` map giving the selected count for each category in
`EXPANDED_CATEGORIES`. Keep the same arguments and package on retries.
The publisher accepts the existing `HF_TOKEN` environment setting or the
standard Hugging Face login cache.

`publish` prints the verified Git revision, pinned tree, and per-file
download URLs under `fund-terms-review/markdown/<manifest SHA-256>/`. Open the
release README for the PyArrow extraction example. Filter the country Parquet
by `source_id` and write `markdown.encode("utf-8")` to `markdown_name`.
The matching `markdown_sha256` verifies the exact original Markdown.
The hashed path makes retries idempotent. Each edition stores its Markdown
in the country partitions. [Private Hugging Face dataset](https://huggingface.co/datasets/gambitech/whitecircle-halo-finance-2026)

`check-regulatory` compares file hashes and routing/amendment row counts at
both the documented revision and current HEAD. It reports all three
routing split files, the amendment review file and the amendment source
manifest independently. Expected routing counts are 355 train, 98 dev and
48 test. The nine historical amendment rows await independent review.
If a verified routing split is missing and restoration is authorized, append
`--restore-missing-routing` to `publish`. It will add the approved routing
bytes and BBRC notice where missing in the same private commit.
[Documented Regulatory Alerts revision](https://huggingface.co/datasets/gambitech/whitecircle-halo-finance-2026/tree/b9184e8e1a7af797bc35cd7b24e37c86e7fcbf3e/regulatory-alerts)
