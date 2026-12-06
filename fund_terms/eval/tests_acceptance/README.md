# Black-box acceptance tests for `fteval`

Run from the project root (tests_acceptance copied to `./tests_acceptance`):

    python -m pytest -q tests_acceptance

Validate the fixtures against `fixtures/cases.jsonl` (independent reference matcher):

    python tests_acceptance/check_fixtures.py

Tests drive only `python -m fteval ...` via subprocess (cwd = project root) and read
`manifest.json`, `predictions.jsonl`, `scores.jsonl`, `report.json`, `report.md`.
Mock predictions and configs are generated into `tmp_path`; hand-computed expectations
are documented in `helpers.py` (partial model) and in the test comments.

Interpretation assumptions: `citation_existence` is micro-averaged over predicted
provision-id *instances*; `precision` with zero predictions and nonzero gold is not asserted.
