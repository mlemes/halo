# RL reward research scripts (2026-12-10)

These are the one-off analysis scripts behind the RL reward decision for the Fund Terms Review arms (V3 and V4). They are kept for provenance. They are not part of the training pipeline.

The scripts ran from local working directories under `/mnt/hdd1/halo-local/`, and their paths are hard-coded to those directories. Each script reads and writes files next to itself (`Path(__file__).parent`). The inputs are not committed because of their size, for example `rollouts.jsonl` at 1.6 GB. Only train-split cases were used.

The write-up is in the planning repository: `candidates/ft-hf-fund-terms-review-br/results/rl-reward-design-2026-12-10.md`.

| Script | What it does | Ran in |
|---|---|---|
| `score_probe.py` | Task score and spread of the 500-case probe (2,000 answers) | `rl-probe-brev-1209/` |
| `analyze_class_policies.py` | Decodes the 4-term White Circle class-policy rewards (weights 1, 2, 4, 8) and measures how far arm B differs from arm A | `calib/class-probe/` |
| `class_policies.json` | The policy texts synced to White Circle. Contains no environment ID. | `calib/class-probe/` |
| `merge_full.py` | Merges the probe and full-pool rollouts (8,404 cases, 33,616 answers), applies the task score, writes the answer-only White Circle input | `rl-full-brev-1210/` |
| `spread_report.py` | Spread and verdict accuracy by country, fund, gold verdict and version (`spread-report.md`) | `rl-full-brev-1210/` |
| `spread-vs-accuracy.html`, `grid.json` | Heatmap of spread versus correct verdicts | `rl-full-brev-1210/plots/` |
| `soft_score.py` | Partial-credit reward: verdict term plus soft finding F1 with credit L1–L4 (`extract`, then `score`) | `rl-full-brev-1210/soft/` |
| `analyze_soft.py` | Spread under each reward variant, plus a sanity check that L4 reproduces the task score (`soft-report.md`) | `rl-full-brev-1210/soft/` |
| `audit_vague.py` | Mistral Large 4 (OpenRouter, provider `mistral`) judging the White Circle vague-question flags; reads `OPENROUTER_API_KEY` from `.env`; cost cap `--max-cost-usd` | `calib/vague-audit/` |
| `analyze_audit.py` | Agreement between the two judges, plus 20 disagreements for a human check (`audit-report.md`) | `calib/vague-audit/` |

Interpreter: `/mnt/hdd1/halo-local/venv/bin/python`. `soft_score.py` and `merge_full.py` import `task_score` from `fund_terms/training/rl`.
