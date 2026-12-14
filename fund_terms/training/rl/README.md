# RL stage: offline GRPO, two matched arms

[Reproduce V6 RL B](../../REPRODUCE.md) · [Measured training groups](../../results/measured-v6.md) · [Validation](../../results/validation-v6-rl.md) · [Strict test](../../results/strict-oot-v6.md)

The final run used audited SFT step 29 and 96 groups of eight frozen responses. Only B used the White Circle penalty. Against SFT, B got 26 more verdicts right across 900 decisions but cleared 93 more cases that needed action.

## Earlier experiments and supporting instructions

[Targeted 96 × 8 release](../../results/targeted-v6.md) · The two training files are identical. Keep V6 RL on hold.

See the [visible evidence diagnostic](../../results/visible-v6.md) for the separate blocks 5–8 experiment and its stop decision.

## December 13 implementation plan

**Offline pipeline implemented.** See [the runbook](AUDITED.md) and the [private HF prompt release](https://huggingface.co/datasets/gambitech/fund-terms-review-rl-audited-384/tree/d92498432bad1536e8bd3b9936d0d47d76e37229). Live scoring, training and evaluation are pending. Use [one audited SFT checkpoint](../sft/README.md#audited-dataset) for both copies. Take balanced 48-prompt blocks from the audited train pool, four shared answers per prompt. Both training jobs together target one SFT training bill. The following recipe supersedes the historical rewards for this new experiment.

- **A** scores zero for an invalid or incorrect verdict and one for a correct clean approval. For correct verdicts needing findings, use `2 × (0.20L + 0.40M + 0.40U)/(P+G)`. P and G count predicted and reference findings. L counts matches on type and clause. M counts one-to-one matches on type, clause, evidence and provisions. U counts matched findings with a useful repair or a question identifying the missing fact.
- **B** uses `max(0, A − 0.20 × flag)`. The [three policy drafts](config/audited_policies.json) check vague requests, specific but irrelevant requests and unsupported findings in Portuguese and English. A vague request gives the recipient no specific fact or document to supply. An irrelevant one asks for a fact that cannot resolve the gap. An unsupported accusation misquotes evidence, misapplies a rule or alleges a contradiction without support.
- Use one Halo White Circle term with the three explicit IDs, compact cited evidence below 200,000 UTF-8 bytes per message and unit weight and exponent. Capture per-policy metrics from Halo’s scorer before scalar aggregation. Check invented IDs and quotes deterministically. A valid pass fraction below one sets flag to 1. Apply the penalty once even for multiple flags. Preserve individual verdicts for audit. Never convert an API error to a pass. Check scoring coverage and actual normalized advantage differences before training.
- The old configs enable tied-group deletion. Set `drop_degenerate_groups: false` for the audited pair. Verify post-sampler IDs and updates. Pass the sampling seeds in the actual requests. Use only a separate project or a verified non-destructive policy sync.
- Run the audited scorer, rollout collector, policy checks, paired merge and preflight before any launch. Evaluate fresh answers from both runs independently, including false alarms, missed defects and valid requests. The prior scripts and policy IDs below reproduce historical runs.

## Earlier experiments

Stage 2 of the [training architecture](../../README.md) (candidate `ft-nemotron`). Code lives in `fund_terms/training/rl/`. Source files are [Apache-2.0](../../LICENSE); `config/grpo_arm_a.yaml`, `config/grpo_arm_b.yaml` and `config/grpo_v6_b.yaml` are adapted from Halo's offline GRPO recipe and keep the [Halo License](../../../LICENSE). The full-size V2 training pilot ran on Brev; the V6 pair and its checkpoints are in [the run record](../../results/rl-v6-runs.md).

The pipeline is single-turn. A rollout is the SFT/eval prompt sent once, with four sampled answers and no tool declaration and no tool call: an offline review, not a tool-using agent. (The earlier forced lookup turn was dropped after the V2 pilot; see [history](#history-the-v2-pilot).) The two arms train LoRA, copying the SFT run's adapter layout, on one 8xB200 node; one H100 serves the rollouts.

| Arm | Reward per completion |
|---|---|
| A (V3) | `0.3 + 0.7 x soft finding F1` (credits `0 / 0.10 / 0.35 / 1.0`, L3 gated on `task_score.is_grounded`), and `0.0` unless the answer parses, predicts the gold verdict and is consistent with its findings (`soft_reward.reward_a`) |
| B (V3) | under the same gate, `0.30 x (1 - 0.33 x w) + 0.70 x soft x (1 - 0.7 x w)`, `w` the flagged share of the answer's applicable White Circle policies (`soft_reward.reward_b`; equals arm A at `w = 0`, range `[0.201, 1.0]`, never negative) |

Both arms train on identical prompts and completions; only `rewards` differs.

## Files (`fund_terms/training/rl/`)

| File | Role |
|---|---|
| `collect_rollouts.py` | `export_digest`: relative path, size and streamed sha256 of every file of the export (weight shards and tokenizer included; an index naming a missing shard is refused); `check_export` compares a recorded digest with a directory. Against any OpenAI-compatible endpoint: one request per answer, `group_size` of them per case, messages exactly `[{"role": "user", "content": <case prompt>}]`, temperature 1.0, `max_tokens` 6144, `chat_template_kwargs {"enable_thinking": false}` and no `tools`/`tool_choice`; a returned reasoning trace is an error, not a dropped field. A row is `case_id`, `stratum`, `prompt`, `completions`, `finish_reasons`, `usage` (only when the server reports it, one entry per completion), `model`, `chat_template_kwargs`. The manifest records the settings, the cases, their prompt hashes, the revision and the export digest. Stratified train-only selection (clean / conflict / missing_evidence) or a frozen prefix with `--case-ids`, resumable, failures to `<out>.errors.jsonl`. |
| `longest_ids.py` | The IDs of the `n` longest train cases whose rendered prompt fits `--max-prompt-tokens`, longest first, ties by ID ascending. It measures with `build_groups.halo_measurer` (prompt tokens only) and writes one ID per line to a new file (an existing file is refused), for the [memory test](#memory-test) through `--case-ids`. |
| `task_score.py` | Strict finding F1 on `fteval.matching` (imported, not edited), over grounded predictions only: clause ID, evidence (a conflict needs some; every quoted entry must occur verbatim in the prompt, whitespace-normalized, `<br>` = space; no word-overlap branch), a conflict's `current_span` verbatim in the prompt plus a different `replacement_span` (empty = deletion), a missing-evidence finding's question, and (since 2026-12-09) every `provision_ids` entry supplied by the prompt (`citations.py`). A pair then scores only if it passes exact per-pair checks before assignment. **Edit facts (round 4):** quantity facts `(comparator, signed Decimal, unit)` and negation facts `(negator, next content word)` are extracted from the current and the replacement span (digits, `25.000`/`25,000`, `%`/percent/por cento, currency, compound number words `ninety-nine`/`noventa e nove`/`dois mil e vinte e seis` as one value, `10 (dez)` restated once, `-40%` signed, `50 or more` = `at least 50`); the facts the edit adds and removes must equal the gold edit's, so a retained fact (a 2026 deadline) that a prediction changes is an added and a removed fact the gold does not have. Exception: a gold quantity with no comparator (`two percent`) is also met by `no more than two percent`; a gold bound (`fewer than 99`) is met by that bound only. Negation is language-specific: Portuguese `não/nem/sem/nenhum/nunca`, English `not/never/nor/without/no longer`, and `no` only as an English determiner (the language is the prompt's: `[DOCUMENTO]` = Portuguese), so `no Brasil` is not a negation. **Round 5:** the facts are read on the source clause: the gold current span is located in the filing, its sentence (cut at line breaks and HTML table/cell/row tags) takes the gold edit and the predicted edit, and the facts the two edits add and remove are compared, so a bare `40%` keeps the clause's `up to` and `45` -> `40` equals `45%` -> `40%` (the span's own facts when a span cannot be placed). Portuguese linking verbs (`sejam`, `são`, `for`, `esteja`...) and English `was/were` are skipped when binding a negation; a day count keeps `business` (`business`/`working` days, `dias úteis`) apart from calendar days (`calendar`, `corridos` and no qualifier are the same); `40 (quarenta por cento)` keeps `%`; the evidence window is the sentence, cut at the paragraph or table cell. Also: same locus, an edit that adds most of what the gold adds, does not reintroduce the gold span, is not another clause's text. **Evidence:** a recognized ID (the gold's evidence slugs and clause ID, or the filing's own `[c-1]` clause line at the gold locus), or an exact contiguous filing passage of at least 40 characters overlapping the gold locus; when the gold locus cannot be resolved in the filing, IDs only. **Question:** at least 50% of the gold question's content terms (EN+PT stopwords and provision IDs removed, light stem). Invalid JSON, malformed shapes or wrong `overall` = 0; an exception while scoring one completion scores it 0 and is counted (`task_score_safe`, `report.scoring_errors`), never aborting the merge. Both empty and verdict agrees = 1. Gold self-score: see below. |
| `build_groups.py` | `prepare` (rows for `score_offline_grpo.py`), `merge` (`arm_a.jsonl`, `arm_b.jsonl`, `report.json`), `fake-wc` (deterministic per-completion `flags` rows, all four policy IDs, seeded). A White Circle row carries one `{policy_id: bool}` dict per completion, holding every policy that applies to that answer (`soft_reward.applicable_policies`); extra keys are ignored if bool, and a row with a missing or malformed dict, a missing applicable policy, mismatched completion count or a non-bool value is dropped as `bad_flags` from both arms. Arm A is `soft_reward.reward_a`; arm B is `soft_reward.reward_b` (the same verdict/consistency gate, its own White Circle formula, never negative). `--case-ids` prices only the listed case IDs and counts the rest in `report.not_selected`; the report carries `reward` (`reward_spec()`: formula `v3`, verdict and findings weights, credits `[0.0, 0.1, 0.35, 1.0]`, `wc_lambda`, both arms' weights, the four policies) and `flag_rates` per policy. Drops a group with missing or malformed flags from both arms and reports equal-reward groups. With `--drop-equal-groups` (the Modal score step always passes it) a group whose four rewards are equal in arm A **and** in arm B is dropped from both arms (`equal_both`, mostly all-zero groups: no advantage in either arm, so no gradient, but compute and a share of the loss's token mean); a group equal in one arm only stays in both, so both arms train on the same cases. The report records `drop_equal_groups`. `merge` measures prompt and completion tokens with Halo's own renderer (`halo_measurer`, which renders with an empty tool list because a row carries none). Arm rows are exactly `{prompt, completions, rewards}`. A production merge needs `--release-sums <SHA256SUMS>` (the dataset release's own file, the Hub snapshot `sft/prepare_data.py` verifies against; the expected train digest is its `train.jsonl` entry, never derived from the file being uploaded), the rollouts' `.manifest.json` (with `--revision`, the export digest and `rollouts_sha256`, the collector's digest of the rollouts' content, recomputed and compared) and `--export-dir` (its digest is recomputed and compared); `--allow-unverified` (smoke only) accepts a bare `--cases-sha256` and no manifest, but a manifest that exists is still checked. It publishes into an owned groups root: `generations/<id>/{arm_a.jsonl,arm_b.jsonl,report.json}` (immutable, content-addressed) plus one `CURRENT` pointer replaced atomically, and refuses a directory holding files it did not write (`.ft-rl-groups` marker). A re-merge of an existing id compares the staged files' hashes with the existing ones and refuses a mismatch. `build_groups.resolve_generation(root)` returns the generation once, after checking the files against the pointer's digests and recomputing the content-derived id (also for a generation directory read directly). The report carries `revision`, `export_digest`, `generation`, `verified`, `scoring_errors`. |
| `soft_reward.py` | The V3 rewards (`FORMULA = "v3"`). `score_answer` parses one answer, credits each (predicted, gold) finding pair by depth (L1 same type `0.0`, L2 same clause, lenient match or ungrounded strict match `0.10`, L3 grounded strict match passing `task_score.is_grounded` `0.35`, L4 the task score's grounded per-pair match `1.0`), assigns pairs greedily highest first and returns `2 x sum(credit) / (predicted + gold)` (1.0 when both sides list no finding), plus `consistent`. `consistent(overall, findings)`: `approvable` needs no finding (an invalid one included), `not_approvable` a conflict finding, `insufficient_information` a missing-information finding and no conflict. Arm A is `0.3 + 0.7 x soft F1`, and 0.0 when the answer is unparsed, has the wrong verdict or is inconsistent. `applicable_policies` maps an `approvable` verdict to the unresolved-fact policy, a conflict finding to the rule-conflict and internal-contradiction policies and a missing-information finding to the vague-question policy; `wc_share` is `flagged / applicable` (0.0 when none applies, a missing applicable key is an error). `reward_b` is 0.0 under arm A's gate, else `0.30 x (1 - 0.33 x w) + 0.70 x soft x (1 - 0.7 x w)` with `w = wc_share` (range `[0.201, 1.0]`, monotone in `w`, and exactly arm A at `w = 0` so the arms differ only where White Circle flags); `reward_b_from` applies it to an already computed `score_answer`, so `build_groups.merge` prices both arms from one score; `reward_spec()` records `formula` (`"v3"`), `credit` (`[0.0, 0.1, 0.35, 1.0]`) and both arms' weights (`b_base`, `b_findings`, `b_verdict_discount`, `b_findings_discount`); `wc_penalty` is kept as `0.7 x w` for callers that price a penalty separately. `task_score.py` stays the evaluation metric. |
| `select_groups.py` | Selects the next round's groups per country by verdict quota and arm A's spread (`select_stratified`). Eligible when `rank_groups` accepts the group by the same rules `build_groups.merge` applies (`build_groups.eligible_reason`: a group of four, a unique train-split case, exactly the case's single prompt), rejects rollouts with duplicate `case_id` or `transcript_hash`, filters overlength prompts/completions before selection when `--tokenizer` and `--max-prompt-tokens` / `--max-completion-tokens` are passed (using `build_groups.halo_measurer`), has a known verdict and a spread at or above the verdict's floor (0.1 for approvable or insufficient_information, 0.2 for not_approvable), has spread greater than 0, and, with `--flags`, has a White Circle flag row with `GROUP_SIZE` completions whose transcript hash is its rollout's and whose `flags` pass `build_groups._valid_flags`. Default quota `not_approvable=0.55, insufficient_information=0.30, approvable=0.15`, largest-remainder rounded to exactly `--per-country`; within each (country, verdict) bucket a distinct RNG seeded by `seed:country:verdict` draws weighted by spread without replacement, with at most one case per `source_sha256` across the whole selection, and a pick removes every remaining version of its source from the bucket at once. A short bucket or a country verdict share below `--min-share` (defaults 0.5 / 0.2 / 0.1) raises `SelectionError`; the CLI exits non-zero and writes nothing. `--rollouts --cases --out-dir --per-country N --seed S [--flags WC_FLAG_ROWS_JSONL] [--quota k=v,...] [--min-share k=v,...] [--tokenizer PATH --max-prompt-tokens N --max-completion-tokens N]` writes `selected.txt` (country, then verdict, then case ID) and `selection.json` (`seed`, `per_country`, `quota`, `counts`, `versions`, `selected_sha256`). `--top` is refused and points at `--per-country`: it filled every slot from the approvable block. |
| `preflight_gate.py` | The CPU gate before a round. Re-prices every selected group with `soft_reward` and writes `gate.json` (`{"passed", "checks": [{name, passed, value}]}`), exiting 0 only when all pass. **G2:** every selected ID is in the rollouts exactly once and is a group of four on the train split whose prompt is exactly its case's, with one valid `flags` dict per completion (`build_groups._valid_flags`); both countries (`BR` and `US`) are present; no two selected cases share a `source_sha256`; per-country verdict shares reach the `select_groups` minimums; and no group has all-equal rewards in either arm. **G3** with sample `z_norm` advantages `(r - mean) / (sample std + 1e-4)` per group (`ddof=1`, as Halo's `halo/trainers/grpo/objective/advantages.py` computes it; a group of one takes std 1.0): no negative reward; wrong-verdict answers score 0 and gate-passing ones at least 0.3 in arm A and 0.2 in arm B; per verdict, mean advantage above +0.20 where the gold agrees and below -0.25 where it disagrees (n recorded); arm B's best answer differs from arm A's in at least 10% of groups and the median per-answer advantage gap exceeds 0.05. `G3d.arm_divergence` also reports informational diagnostics: arm-B contrast (G3d values) on `not_approvable` + `insufficient_information` groups only (`non_approvable_and_insufficient`), and the `UNRESOLVED_FACT` flag rate among gate-passing `approvable` answers (`approvable_unresolved_fact`). `--groups-dir` calls `build_groups.resolve_generation` whenever `report.json` exists or when given a groups root (verifying content digests and refusing tampered or renamed dirs; a bare directory holding `arm_a.jsonl` without `report.json` is read flat for smoke tests), requires `report.json` to match this reward spec (reporting `verified` as informational; the train path refuses unverified generations), and compares `arm_a.jsonl` / `arm_b.jsonl` rewards with the recomputed ones (multiset of sorted per-group tuples, tolerance 1e-9). |
| `calibrate_policies.py` | Policy calibration. `select` picks train-only cases spread over categories. `generate` has a writer model (OpenRouter, provider pinned, `allow_fallbacks: false`, a `--max-cost-usd` cap counted from the reported upstream cost, resumable) write four labelled answers per case: `invented_citation`, `approval_unresolved`, `clean_citation` and `clean_open_question`. `check` drops any answer whose quotes, provision IDs or verdict contradict its label. `wc-rows` writes rows for `score_offline_grpo.py`. `judge` asks an LLM judge for both policies. `report` gives per-policy tp/fp/fn/tn, precision and recall for all/BR/US per judge, and matches White Circle outputs by exact prompt and answer text. Key: `OPENROUTER_API_KEY`, never printed. |
| `citations.py` | The provision-ID check `task_score.is_grounded` applies. A cited ID is valid if the prompt's regulatory context lists it as `[id]`, or if it extends the longest listed parent with segments that each appear, in order, as an inline `(x)` marker in that parent's text (U.S. sub-items such as `sec-23c-3-b-4-i-D`); surrounding brackets are ignored. A prompt with no regulatory-context section is not checked. It accepts all 23,649 train and 10,287 validation gold citations. |
| `config/whitecircle_policies.json` | One policy since 2026-12-09: approval despite unresolved required fact (v2, live). The invented-clause policy was removed after calibration: citation existence is checked in code (`citations.py`). |
| `config/calibration_policies.json` | The two-policy set (v2 text) the calibration labels expect, in order: invented clause or citation; approval despite unresolved required fact. `calibrate_policies.py` refuses any other set. |
| `config/score_wc_unresolved.yaml` | The `whitecircle` term, `view: full`, policy `37f1efd5-d76d-4d0a-825d-98c43679042c` (v2, live); `environment_id` stays a placeholder until the score run. Scored over the answer alone (`modal_app.WC_POLICY_VIEWS`). |
| `wc_views.py` | What each policy's White Circle call sees. `compact`: the instructions, an index of the provision IDs supplied (rule text dropped) and the document, split into user messages of at most 200,000 bytes at line breaks (White Circle refuses a message over 262,144 bytes). `answer_only`: a one-line stub prompt, so only the answer is judged (the view arm B uses). `compact` is kept for re-running the calibration. Section markers count only at a line start. `VIEW_VERSION` is part of the cache key. |
| `config/grpo_arm_a.yaml`, `grpo_arm_b.yaml` | Adapted from the Nemotron 3.5 Lightning EP8 offline recipe (Halo License; see above), with the SFT run's LoRA layout copied from `sft/configs/nemotron-3.5-lightning-ep8-lora-fund-terms.yaml`: `use_peft`, `lora_r` 32, `lora_alpha` 64, the same target modules and `merge_expert_lora_on_save` (a servable, full-tensor checkpoint at every save, which `param_check.py` reads). V5 values: `kl_beta: 0.04` (a small anchor to the frozen reference policy), `learning_rate: 1.0e-05`, `advantage_method: z_norm`, `loss_type: grpo`, `min_log_prob: -1.0` and `initial_min_log_prob: -1.0` (a constant floor), `drop_degenerate_groups: true`, `test_size: null` with `eval_strategy: "no"` and `generate_eval_examples: false`, `ep_buffer_backend: legacy` (the SFT run's choice; at 92k tokens/rank the elastic DeepEP buffer can deadlock), `save_steps: 6` with `save_total_limit: 2`, `warmup_steps: 0`, `fp32_grad_reduce: true`, and `max_prompt_length` 92,160, so 92,160 + 6,144 completion = 98,304, the row length SFT measured on 8xB200. 8 ranks x 1 row x 8 accumulation = 64 rows = 16 groups of 4 per step; the selection is 96 groups per country (192 groups, 768 rows), exactly 12 steps, so the saves at steps 6 and 12 are both kept (`arm_guard.optimizer_steps` / `save_plan`). The two files differ only in `dataset`, `output_dir`, `run_name`, and share seed 1234. `model_name_or_path` and `max_prompt_length` below are the settings the CPU export check verifies. |
| `modal_app.py` | App `ft-rl`: `rollouts` (H100, vLLM, the eval's serve flags and no tool parser), `score` (refused: Halo's scalar scorer cannot price arm B, see `SCORE_REFUSAL`), `cpu_checks` (GPU-less Modal function on the same Volume: before training it resolves the generation once, runs the cheap JSON guards first — `verified`, reward spec, generation id, both configs' caps, `arm_guard` and `save_plan` — and only then hashes the ~60 GB V2 export; after training it checks the newest checkpoint with `param_check.require_change`, or `param_check.require_finite` under `--pilot --memtest`, *before* binding it in `generation.json` and committing) and `train` (B200:8, `public.ecr.aws/whitecircle/halo@sha256:8281879…`, blackwell-1.3.0, the image SFT V2 trained on; re-checks the cheap report fields, then trains into a fresh `runs/grpo-arm-<arm>/attempt-<time>-<id>/` directory with `torchrun` wrapped in `try/finally: volume.commit()` so logs and intermediate checkpoints survive OOM/crash: Halo's `output_dir` is `<attempt>/out`, and `generation.json` sits beside it in `<attempt>/`, written after the CPU export checks pass, getting the checkpoint's path (`out/checkpoint-N`) only after the post-train check passes; helpers in `train_attempt.py`). `rollouts`, `groups_generation`, `cpu_checks` and `train` start with `volume.reload()` (a warm container's snapshot predates the previous step's commit) and commit after their writes. `--arm both` trains a then b from one resolved generation; `--generation <id>` pins it for a single arm. Written, never deployed. |
| `arm_guard.py`, `param_check.py` | The guard that an arm still has an unequal-reward group after Halo's holdout split and DP-rank trimming, modelled on `MultiGroupSampler` (contiguous per-rank blocks, each rank cut to the smallest rank's batches) and `_z_norm` (an unequal group has at least two rows with a nonzero advantage): a group is lost only when every such row can fall among the dropped rows of the ranks it overlaps (`max_groups_removable`, checked against brute force). 7 groups of 4 on 8 ranks with one unequal group trains; 9 groups on 8 ranks may not. `optimizer_steps` mirrors `MultiGroupSampler` (`per_rank_batches = (rows // dp) // batch_size`, sizing from `unequal` under `drop_degenerate_groups`) and `save_plan` checks that the final step is saved and no planned save is rotated out (`cpu_checks("export")` enforces it). `param_check` does index-aware (`weight_map`, else `model.safetensors`) tensor comparison, grouping keys by `(base_shard, trained_shard)` with at most one open handle per side, comparing same-dtype tensors with `torch.equal` and promoting mismatched dtypes via `torch.result_type` (no `.float()` copy and no lossy `fp16`/`bf16` cast); `cpu_checks("params")` runs `require_change` (or `require_finite` under `--pilot --memtest`) against the V2 export before binding the checkpoint. |
| `transcripts.py`, `wc_cache.py` | One hash for a full history (the one user message + ordered finals) used to match White Circle rows; the scoring cache (key = transcript hash + policy config) so a retry scores only unresolved rows, and a guard that parses `score_wc.yaml` (only `environment_id` and policy ids are checked for placeholders) and refuses a wrong policy count or an unconfirmed active-policy count. The cache is per completion, so partial scorer output (Halo drops completions it cannot score) combines across retries; lines carry `v: 2` (round-2 `{key,row}` lines are refused with a message, unversioned `{key,reward}` lines are read), and per-completion lists the scorer writes beside `rewards` are emitted by `assemble` aligned with the completions. Halo's offline scorer (`halo/entrypoints/offline_reward_scoring.py:68`) reduces every term to one weighted scalar per completion and writes only `rewards`, so the per-policy pass/fail and usage are discarded before our code sees them. **Known limit (M4), not patched:** `build_groups.py merge` prices arm B from per-completion `flags`, while the score path still writes the aggregate `rewards` plus each policy's own `wc_<name>` list, so turning those into flags rows stays open (the local smoke's `fake-wc` writes flags directly). Since 2026-12-09 each policy listed in `WC_POLICY_VIEWS` is scored in its own call and cache (`{tag}.<name>.cache.jsonl`), and `wc_cache.combine` writes the mean as `rewards` plus each policy's own list (`wc_<name>`) into `/vol/rl/wc/<tag>.jsonl`. The score step lists one policy, `unresolved`; the V2 reward needs the other three as well. The `fteval` White Circle stage reports the mean policy score of the evaluated model on eval cases. A per-policy breakdown in one pass stays **open** (it needs the scorer to write the per-term values). |
| `tests/`, `helper_tests/` | Offline tests incl. an end-to-end run with a mock endpoint. |

## Gold self-score

The gold answer scored as the prediction, per gold finding (one-finding gold, same verdict), 2026-12-07. Seeded sample: `random.Random(0).sample` of 800 train cases (1,922 findings; the round-3 sample of 1,848 findings used another draw) and all 1,362 validation cases (6,746 findings):

| Split | Before round 3 | After round 3 (round-3 scorer) | After round 4 (exact facts) |
|---|---|---|---|
| train, round-3 draw (1,848 findings) | 1656 (89.6%) | 1799 (97.4%) | not rerun on that draw |
| train, `Random(0)` draw (1,922 findings) | | 1855 (96.51%) | 1855 (96.51%) |
| validation (6,746 findings) | 6490 (96.2%) | 6729 (99.75%) | 6729 (99.75%) |

After round 5 (clause-based facts, same `Random(0)` 800-case draw and all validation cases): train 1855 (96.51%), validation 6729 (99.75%), whole-case 689 of 743 and 1328 of 1345; the failing sets are identical to round 4 (67 train, 17 validation, no new failure, none fixed).

Run the current scorer against the original dataset release from the checkout root. The script scores all validation
cases and the same `Random(0)` sample of 800 train rows in release order.

```bash
python3 fund_terms/training/rl/gold_self_score.py /path/to/dataset-release
```

Whole-case, round 4: validation 1328 of 1345 cases with findings, train draw 689 of 743, identical to the round-3 scorer. No gold that passed before fails now (the same 67 train and 17 validation findings fail, set-equal). The first exact-facts version lost 40 validation and 51 train golds: `10 (dez) anos` states a number twice and the facts of the gold were not equal to themselves, and a gold quantity with no comparator was matched against its own `no more than` form; both are fixed (the restated number is kept once; the bare-quantity exception is per fact).

Adversarial answers, round-3 scorer -> round 4 (synthetic filing in `tests/test_task_score_round4.py`, the fixture case 5 for round 3): changed retained deadline 2026 -> 2027 `1.0 -> 0.0`; prediction `40%` for gold `-40%` `1.0 -> 0.0`; `at least 60 shares`, `50 dollars` and `2027` against a gold that keeps 50 shares and 2026 `1.0 -> 0.0`; `ninety-nine` for gold `99` `0.0 -> 1.0`; a 309-digit numeral `OverflowError -> 1.0` (value) and a failing completion `0.0`, counted. Already 0 before this round on these constructions (they hold now): `at most 50`/`at most 60 shares`/`at most 50 dollars` against `at least 50`, PT `no Brasil` not a negation, `shares worth than less` evidence, website question for a deduction question. Round 3's list (`no fewer than 99 shares` 0.0, `less than 99 shares` 1.0, fabricated clause with evidence `a` 0.0, weather question 0.0) is unchanged.

Whole-case (all findings together): validation 1216 -> 1328 of 1345 cases with findings (90.4% -> 98.7%), train sample 605 -> 694 of 734 (82.4% -> 94.6%). The earlier "804 of 806" came from a 1-in-25 sample that did not show these failures. What was wrong with the scorer: multi-word gold evidence IDs (`REMUNERAÇÃO/Taxa Global`, `Capítulo VI`) were treated as quotes missing from the prompt (now the case's own IDs are recognized), and `<br>` in a gold span against a line break in the prompt (now read as whitespace). Still below 1.0 (17 validation, 47 train findings): the gold `current_span` is not a verbatim stretch of the document (two PDF columns interleaved in the prompt, or a span cut mid-word), so no prediction that quotes the document can match it; and 2 train findings with `current_span` `$[]`, which `fteval.matching` tokenizes to nothing. These are dataset defects, not scorer ones.

Adversarial answers on fixture case 5 (`eval/fixtures/cases.jsonl`, gold `fewer than 99 shares`): `no fewer than 99 shares` 1.0 -> 0.0; the equivalent `less than 99 shares` 0.0 -> 1.0 (0.75 -> 1.0 in the full four-finding case); fabricated clause with evidence `["a"]` 1.0 -> 0.0; `What is the weather under sec-23c-3-b-1?` 1.0 -> 0.0.

## Frozen V2 training prompts

The production list in [v2-train-ids.txt](config/v2-train-ids.txt) fixes the prompt order for both RL arms. It contains 8,407 IDs from the original 8,917-row training split at dataset revision `4ef6fc69794dc2bbe639ec5e9a8f3f20fd713d5b`. No validation or test answers entered selection. The raw split is still the input to collection and is verified against the release SHA-256. The ordered ID file hashes to `8f2b3959733c942232fcd7b115e530fc64d27ae75d7dc3a06572e40b7601db8c`.

On the seeded 800-case training sample, 67 findings in 54 cases missed full credit when scored against themselves. The 17 validation misses came from 17 cases. In all 84 findings the labeled current span was absent from the normalized reviewer prompt. We kept the original labels and reward rule. We held a whole training case out of rollouts if its reference answer could not earn 1.0. This held out 510 cases. The eligible pool contains 715 clean, 4,018 conflict and 3,674 missing-evidence cases. The reported test scores still cover the original frozen evaluation subset.

The freeze script shuffles each training stratum with seed 1234 and interleaves them in that order. The pilot uses the first eight IDs and four responses per prompt. A larger run uses a longer prefix of this same order, with its size chosen against the pilot’s measured cost. Rebuild and compare the list from the checkout root:

```sh
python fund_terms/training/rl/freeze_train_pool.py "$SNAPSHOT/train.jsonl" /tmp/rebuilt-v2-train-ids.txt --workers 4
cmp /tmp/rebuilt-v2-train-ids.txt fund_terms/training/rl/config/v2-train-ids.txt
```

Generate the V2 responses once. After collection, check the rollout manifest’s ordered IDs against the chosen prefix, the model revision against `c6cc4ff219bfa910c69b5f3478759f41f63679c9`, and the completed row count against the requested group count. The manifest’s `rollouts_sha256` binds the saved answers. Score that file once, inspect drop reasons for the two arms, and use one resolved group generation for both training runs. The receipt below records the completed pilot.

## Offline checks

```bash
python3 -m pytest fund_terms/training/rl -q
python3 -m py_compile fund_terms/training/rl/modal_app.py
```

## History: the V2 pilot

**This section is history.** It records the 2026-12-08 pilot of the lookup-turn design, which has since been removed:
`lookup_tool.py` and its tests are deleted, `collect_rollouts.py` sends the SFT/eval prompt alone, and the types in
`tests/` no longer build a tool history. The frozen pilot responses stay on disk as evidence; nothing below describes
how the pipeline runs now.

V2 produced 32 responses to eight frozen training prompts. Nineteen contained text and 13 contained only whitespace. All 32 stopped before the 6,144-token limit and earned zero task reward. All eight first turns sent a review as arguments to the lookup tool. The tool rejected all eight. Halo could not render seven of the tool calls for training. The one renderable group had four whitespace-only responses. Neither reward arm can learn from this batch: multiplying zero by a White Circle score still gives zero. The two Brev allocations used an estimated $5.71 in GPU time ($5.73 with the storage allowance, under the $10 cap). The Nebius startup failed before inference. The Lambda H100 PCIe generated the answers. Both instances were released. [Pilot receipt](config/v2-pilot-receipt.json)

**Cause (audit of 2026-12-08).** Seven of the eight lookup-turn tool calls are exactly 512 tokens long, the lookup cap in `collect_rollouts.py:285`, and stop inside an unterminated JSON string. That truncation is why Halo could not render them. The eighth (165 tokens) is a complete review object with neither `id` nor `quote`. The collector does not save the lookup turn's `finish_reason`, so the truncation is inferred from the token count. None of the 8,917 SFT examples contains a tool call, so the forced lookup is outside what V2 learned. The named `tool_choice` did not hold the arguments to the tool schema; the reason is unverified. The receipt's `max_completion_tokens: 8` covers only the one renderable group. The 18 parseable text answers are review JSON: nine had the right verdict but no strict finding match. Before the next pilot, record the lookup turn's finish reason and usage, reject extra keys in the tool schema, and either make the lookup optional or add tool-call examples to SFT.

The saved transcript and answer digest is `da6681fd12c9306a4840e4224694a5881e8228ab1ec45ab4b37aad207f6b9ff4`. The receipt also pins the exact JSONL bytes, manifest, checkpoint tree and serving image. The private JSONL and manifest were backed up on a second disk. Keep these responses as pilot evidence. Hold live policy scoring and both RL runs. Before collecting a new batch, test that the first turn sends an evidence ID or quote and the final turn returns the review. A new pilot must demonstrate trainable groups with different task rewards.

Recompute the task rewards from the checkout root using the private files. This pilot prints `32 responses; 0 groups with unequal task rewards`.

```sh
PYTHONPATH=fund_terms/training/rl python - "$PILOT_DIR/rollouts.jsonl" "$SNAPSHOT/train.jsonl" <<'PY'
import json
import sys
from pathlib import Path

from collect_rollouts import read_jsonl, rollouts_digest
from task_score import score_case_completions

pilot, train = map(Path, sys.argv[1:])
receipt = json.loads(Path("fund_terms/training/rl/config/v2-pilot-receipt.json").read_text())
assert rollouts_digest(pilot) == receipt["rollouts_sha256"]
rows = {row["case_id"]: row for row in read_jsonl(pilot)}
with train.open() as source:
    rewards = {
        case["id"]: score_case_completions(rows[case["id"]]["completions"], case)
        for line in source if (case := json.loads(line))["id"] in rows and case["split"] == "train"
    }
assert set(rewards) == set(rows) == set(receipt["first_eight_ids"])
print(f"{sum(map(len, rewards.values()))} responses; "
      f"{sum(len(set(group)) > 1 for group in rewards.values())} groups with unequal task rewards")
PY
```

For a future pilot that passes the checks, stage the matching 29-file pinned Hub snapshot and rollout artifacts on the private `ft-rl` Volume. Create the White Circle environment and policies from `config/whitecircle_policies.json`, record their IDs in `config/score_wc.yaml`, and configure the `whitecircle` Modal Secret. For a one-policy 32-check pilot deactivate the other policies **in the White Circle environment** (the scorer sends every active policy whatever `score_wc.yaml` lists), trim `policies:` to the one id and pass `--policies 1 --active-policies 1`. `--active-policies` is your confirmation of the server side, and the score step refuses to run without it.

```bash
SNAPSHOT=/path/to/dataset-release
V2_SNAPSHOT=/path/to/pinned-hub-snapshot
PILOT_DIR=/path/to/private/saved-pilot
REVISION=c6cc4ff219bfa910c69b5f3478759f41f63679c9
(cd "$SNAPSHOT" && sha256sum -c --ignore-missing SHA256SUMS)
modal volume create ft-rl
modal volume put ft-rl "$SNAPSHOT/train.jsonl" rl/cases/train.jsonl
modal volume put ft-rl "$SNAPSHOT/SHA256SUMS" rl/cases/SHA256SUMS
SHA=$(awk '$2 == "train.jsonl" || $2 == "*train.jsonl" {print $1}' "$SNAPSHOT/SHA256SUMS")
modal volume put ft-rl "$V2_SNAPSHOT" checkpoints/v2-export
modal volume put ft-rl "$PILOT_DIR/rollouts.jsonl" rl/rollouts/pilot.jsonl
modal volume put ft-rl "$PILOT_DIR/rollouts.jsonl.manifest.json" rl/rollouts/pilot.jsonl.manifest.json
# arms built locally (see "Per-policy scoring" below), then:
modal volume put ft-rl "$GROUPS_ROOT" rl/groups/pilot
modal run fund_terms/training/rl/modal_app.py --step train --arm both --pilot
```

Use the pinned dataset release and its own `SHA256SUMS`. Set `REVISION` to the immutable V2 export commit or hash.

The manual commands below are the collection as it stood at the time; the frozen December 8 batch failed its offline checks. The design decision that followed was to drop the tool turn, not to repair it: the SFT data holds no tool call, so a model trained on it cannot emit one.

```bash
python fund_terms/training/rl/collect_rollouts.py --cases /vol/rl/cases/train.jsonl --out /vol/rl/rollouts/pilot.jsonl \
  --base-url http://127.0.0.1:8000/v1 --model v2-export --n-cases 8 --seed 1234 --group-size 4 \
  --case-ids fund_terms/training/rl/config/v2-train-ids.txt \
  --revision "$REVISION" --model-dir /vol/checkpoints/v2-export --cases-sha256 "$SHA"
python fund_terms/training/rl/build_groups.py prepare --rollouts /vol/rl/rollouts/pilot.jsonl --out /vol/rl/unscored/pilot.jsonl
mkdir -p /vol/rl/wc
python scripts/before_training/score_offline_grpo.py fund_terms/training/rl/config/score_wc.yaml \
  --input /vol/rl/unscored/pilot.jsonl --output /vol/rl/wc/pilot.jsonl
python fund_terms/training/rl/build_groups.py merge --rollouts /vol/rl/rollouts/pilot.jsonl --cases /vol/rl/cases/train.jsonl \
  --wc-scored /vol/rl/wc/pilot.jsonl --out-dir /vol/rl/groups/pilot \
  --group-size 4 --tokenizer /vol/checkpoints/v2-export --max-prompt-tokens 92160 --max-completion-tokens 6144 \
  --release-sums /vol/rl/cases/SHA256SUMS --export-dir /vol/checkpoints/v2-export --drop-equal-groups
```

Follow `CURRENT` to `generations/<id>/report.json` for group counts, drop reasons and equal-reward groups per arm.
The pilot lets you check whether White Circle catches unsupported claims in the final answer. You can also check the
rendered prompt lengths and verify that the GRPO loss applies to the completion.

## Per-policy scoring

The V2 verdict-gated rewards price arm B from the per-completion `flags` of four policies (`soft_reward.POLICIES`):
unresolved fact, rule conflict, internal contradiction and vague question. Halo's scalar scorer keeps only one weighted
reward per completion, so the Modal score step now refuses (`modal_app.SCORE_REFUSAL`) and the arms are built locally,
then uploaded to `/vol/rl/groups/<tag>`, where the train step reads them. The 2026-12-09 one-policy score step (answer
alone, `rewards` and `wc_unresolved` in `/vol/rl/wc/<tag>.jsonl`) is history. Invented citations are not a White Circle
policy: `task_score.py` refuses them in both arms (`citations.py`).

```bash
R=fund_terms/training/rl; X=$R/research/rl-reward-2026-12-10
python $R/combine_rollouts.py --shards $SHARDS --shard-cases $SHARD_CASES --cases "$SNAPSHOT/train.jsonl" \
  --export-dir "$V2_SNAPSHOT" --out rollouts.jsonl
python $R/select_groups.py --rollouts rollouts.jsonl --cases "$SNAPSHOT/train.jsonl" --out-dir sel \
  --per-country 96 --seed 1234 --tokenizer "$V2_SNAPSHOT" \
  --max-prompt-tokens 92160 --max-completion-tokens 6144
# White Circle: a private copy of $X/armb_policies.example.yaml with the environment id filled in
python $X/wc_policy_flags.py armb_policies.yaml --rollouts rollouts.jsonl --write-input wc-in.jsonl \
  --ids sel/selected.txt --output flags.jsonl --concurrency 16
python $X/make_flag_rows.py --rollouts rollouts.jsonl --wc-in wc-in.jsonl --flags flags.jsonl --out wc-flag-rows.jsonl
python $R/build_groups.py merge --rollouts rollouts.jsonl --cases "$SNAPSHOT/train.jsonl" --wc-scored wc-flag-rows.jsonl \
  --case-ids sel/selected.txt --out-dir groups --group-size 4 --tokenizer "$V2_SNAPSHOT" \
  --max-prompt-tokens 92160 --max-completion-tokens 6144 --release-sums "$SNAPSHOT/SHA256SUMS" --export-dir "$V2_SNAPSHOT"
modal volume put ft-rl groups rl/groups/v2
```

`cpu_checks("export")` checks the groups' `export_digest` against the export on the Volume before training, so combine and merge must use the
same V2 export that is uploaded to `checkpoints/v2-export`.
`--tag` names what a step writes and the groups root it trains on (`rl/groups/<tag>`); `--rollouts-tag` names the
rollouts file (`rl/rollouts/<rollouts-tag>.jsonl`) and defaults to the `--tag`.

## Policy calibration (2026-12-09)

On 2026-12-09 the environment and both policies were created from `config/whitecircle_policies.json` (that two-policy set is kept as `config/calibration_policies.json`, which `calibrate_policies.py judge` requires)
(`create-whitecircle-policies`, after a clean `--dry-run`). The `whitecircle` SDK came from `uv.lock` (0.2.0).
GPT-6.2 Sol wrote four labelled answers for each of 20 train cases (seed 0, 10 BR and 10 US), 80 in all. All 80 passed `check`.

```bash
set -a; . ./.env; set +a   # OPENROUTER_API_KEY, WHITECIRCLE_API_KEY, WHITECIRCLE_ENVIRONMENT_ID
C="$WORK_DIR"; T="$SNAPSHOT/train.jsonl"; R=fund_terms/training/rl   # SNAPSHOT: the pinned sft-2026-12-06 folder
python $R/calibrate_policies.py select --cases $T --n-br 10 --n-us 10 --seed 0 --out $C/ids.txt
python $R/calibrate_policies.py generate --cases $T --ids $C/ids.txt --model openai/gpt-6.2-sol --out $C/drafts.jsonl --max-cost-usd 8 --timeout 900
python $R/calibrate_policies.py check --cases $T --drafts $C/drafts.jsonl --out $C/examples.jsonl
python $R/calibrate_policies.py wc-rows --examples $C/examples.jsonl --out $C/wc-rows.jsonl
# a copy of config/score_wc_unresolved.yaml per policy version tested, with the environment id filled in, then:
python scripts/before_training/score_offline_grpo.py $C/score_p0.yaml --input $C/wc-rows.jsonl --output $C/wc-p0.jsonl
python $R/calibrate_policies.py judge --examples $C/examples.jsonl --policies $R/config/calibration_policies.json \
    --model mistralai/mistral-large-4-0 --provider mistral --out $C/judge-large4.jsonl --max-cost-usd 6 --timeout 600
python $R/calibrate_policies.py report --examples $C/examples.jsonl --wc-p0 $C/wc-p0.jsonl --wc-p1 $C/wc-p1.jsonl \
    --judge mistral-large-4=$C/judge-large4.jsonl --out $C/report.json
```

| Judge (20 positives and 60 negatives per policy) | Invented clause: caught / false flags | Unresolved fact: caught / false flags |
|---|---|---|
| White Circle | 0/20, 0/60 | 6/20, 0/60 |
| Mistral Large 4 | 19/20, 0/60 | 20/20, 0/60 |
| Mistral Medium 3.5 | 4/20, 0/60 | 20/20, 7/60 |

**Message limit and per-policy views (implemented 2026-12-09).** White Circle refuses any message over 262,144
bytes (`Content field 'content' is too large`), and `on_error: invalid` then drops the completion: 68.1% of BR and
8.3% of US train prompts are over it. Policy v2 then measured best on short inputs, so `modal_app.score` now sends each
policy its own view (`wc_views.py`). Invented clause gets the compact prompt: all 8,917 train prompts pass, 438 need 2 or 3
messages, and the largest message is 200,000 bytes. Unresolved fact gets the answer alone. Policy v2 through these
views, live on the 80 calibration answers: invented clause 5/20 caught (BR 0, US 5) with 1 false flag in 60;
unresolved fact 20/20 with 0 false flags. Full write-up: planning repo
`candidates/ft-hf-fund-terms-review-br/results/wc-calibration-2026-12-09.md`.

**Invented citations moved to code (2026-12-09).** Further White Circle tests on the same answers: an article-grouped
index, a step-by-step policy text (v3), an excerpt of the cited articles, and the cited provisions' own text with an
explicit "NOT SUPPLIED" note (as user, system or tool message). White Circle peaked at 15/20 with 12 false flags, and at
10/20 even when told the ID was not supplied. Mistral Large 4 on the full prompt missed 1 of 20. `citations.py` caught
20/20 with 0/60 false flags and accepts every gold citation, so `task_score.is_grounded` now applies it in both arms, and
the invented-clause policy was detached from the White Circle environment.

## Memory test

The pilot's eight frozen cases are a stratified sample and can all be short, so a pilot run says little about memory at
the arm configs' 92,160-token prompt cap. The G4 memory test trains **16 cases** (64 rows = 1 full optimizer step on
8xB200 with `per_device_train_batch_size: 1` and `gradient_accumulation_steps: 8`) near the cap.

### Building the 16-case memtest list

An all-zero 16-case selection fails `arm_guard` (and produces zero advantages and no LoRA gradient). The 16-case
memtest list must include **at least 1 group with unequal rewards in BOTH arms**: pick the longest kept prompts under
92,160 tokens that still carry reward spread in both arms (or take the longest prompts from `longest_ids.py` and
ensure at least 1 slot — replacing the shortest zero-spread slot if needed — is the longest case from your collected
rollouts whose rewards are unequal in both arm A and arm B).

```bash
# 1. Start from the longest kept train prompts under the 92,160-token cap:
python fund_terms/training/rl/longest_ids.py --cases "$SNAPSHOT/train.jsonl" \
  --tokenizer "$V2_SNAPSHOT" --max-prompt-tokens 92160 --n 16 --out longest.txt
# 2. If merging those 16 rollouts reports unequal_reward_groups.arm_a == 0 or arm_b == 0,
#    pick a larger prefix (e.g. --n 64), score/merge locally, and keep the 16 longest cases
#    such that >= 1 case has unequal rewards in BOTH arm A and arm B (write to memtest-ids.txt).
modal volume put ft-rl memtest-ids.txt rl/cases/memtest-ids.txt
```

Then run under the `memtest` tag so neither the shakedown nor a full run is overwritten. The merge keeps equal-reward
groups (no `--drop-equal-groups`) so all 16 long groups (64 rows) stay in the step; `--pilot` disables warmup,
holdout split, eval and `drop_degenerate_groups`; `--memtest` (which requires `--pilot`) skips **only**
`param_check.require_change` while still requiring `arm_guard`'s `unequal > 0` check before training and a finite
checkpoint after training:

```bash
modal run fund_terms/training/rl/modal_app.py --step rollouts --pilot --n-cases 16 --tag memtest \
  --case-ids /vol/rl/cases/memtest-ids.txt --revision "$REVISION" --cases-sha256 "$SHA"
# price the 16 groups locally (with real or fake flags), keep equal groups, check unequal_reward_groups >= 1 in both arms, upload:
modal volume get ft-rl rl/rollouts/memtest.jsonl rl/rollouts/memtest.jsonl.manifest.json .
python fund_terms/training/rl/build_groups.py fake-wc --in memtest.jsonl --out memtest-flags.jsonl
python fund_terms/training/rl/build_groups.py merge --rollouts memtest.jsonl --cases "$SNAPSHOT/train.jsonl" \
  --wc-scored memtest-flags.jsonl --out-dir groups-memtest --tokenizer "$V2_SNAPSHOT" --max-prompt-tokens 92160 \
  --max-completion-tokens 6144 --release-sums "$SNAPSHOT/SHA256SUMS" --export-dir "$V2_SNAPSHOT"
modal volume put ft-rl groups-memtest rl/groups/memtest
modal run fund_terms/training/rl/modal_app.py --step train --arm a --pilot --memtest --tag memtest
```

The rollouts step runs on one H100 and the train step runs one full 64-row LoRA step on 8xB200. What it proves is
limited to the rows it trained: read `lengths` in the generation's `report.json` (longest prompt and completion
actually trained). The prompts are near 92,160 tokens, while completions are V2's real answers, usually far below
6,144 tokens, so a pass shows that prompts near 92,160 tokens fit with realistic answers, not that a 98,304-token row
does. If a row does not fit, the run fails with an out-of-memory error rather than truncating a prompt, and `train`'s
`try/finally: volume.commit()` preserves `<attempt>/out/log/run.log`.

### What to read in the memtest log before paid 12-step training

Inspect `<attempt>/out/log/run.log` and the `cpu_checks("params")` summary before launching both 12-step arms:

- **Step-1 `kl`:** confirm the KL anchor (`kl_beta: 0.04`) is finite and well-behaved (near zero at step 1 when LoRA
  `B = 0`, never `NaN`/`Inf` or exploding).
- **`grad_norm`:** confirm a non-zero, finite gradient norm on step 1 (proves the unequal-reward group propagated
  non-zero advantages into the LoRA adapters).
- **`negative/logps` (`negative/logps_unclamped`):** check what fraction of negative-advantage tokens survive the
  `min_log_prob: -1.0` floor; if nearly all negative tokens are clamped, revisit `min_log_prob` before spending on 12
  steps.
- **Weight delta norm / changed tensors:** inspect the merged checkpoint delta against `/vol/checkpoints/v2-export`
  (`cpu_checks("params")` reports `changed` / `unchanged` counts, and compute the L2/max delta norm on a moved LoRA
  target weight); confirm `learning_rate: 1.0e-5` produces non-trivial bf16 weight movement rather than rounding to
  zero.

## Open problems

1. **`max_prompt_length`** is an explicit, measured setting: 92,160 in both arms, so 92,160 + 6,144 completion = 98,304, the row length SFT measured on 8xB200. Halo tokenizes with `truncation_mode="keep_end"`, so a prompt above the cap loses the task instructions and rules. `build_groups.py merge --tokenizer <V2 export> --max-prompt-tokens <cap> --max-completion-tokens <cap>` measures every prompt the way Halo's offline GRPO trains it (`halo_measurer`: `render_chat_template` with an empty tool list and no generation prompt, completion = full render minus prompt render, `tokenize_prompt_completions` with the model's end-of-turn ids), drops a group over either cap from both arms identically (`overlength`, `overlength_completion`; a completion over 6144 would lose the tail of its scored JSON) and writes `lengths` (max/mean prompt tokens, max completion tokens, both caps) to `report.json`; `modal_app.py` takes both caps from the arm configs and `cpu_checks("export")` refuses a config that differs before the GPU container boots. Memory at the cap on 8xB200 is what the [memory test](#memory-test) measures; it has not been run yet.
2. **LoRA hyperparameters:** the arms copy the SFT run's adapter layout (r 32, alpha 64, the same targets) and
   `merge_expert_lora_on_save: true`, so every save is a servable checkpoint and `param_check.py` compares full tensors.
   `learning_rate: 1.0e-05` over the 12 selected steps is a starting point, not a measured one.
3. **Only the four finals carry loss.** The prompt is one user message and each completion is one assistant turn, so
   the supervised span is the final answer alone; the local smoke asserts the decoded span.
4. **Document evidence** is whatever the model writes in the final JSON: there is no lookup, so an answer that quotes a
   clause the prompt does not contain is not grounded (`task_score.py` scores it 0). Since 2026-12-09 the same holds for a
   provision ID the prompt does not supply (`citations.py`); White Circle did not catch these reliably (calibration below).
5. **Equal-reward groups** teach nothing; `report.json` counts them. Halo's `drop_degenerate_groups` can skip them at tokenization.
6. **White Circle** policies need calibration and a freeze before any comparison (first pass below; no specialist-reviewed examples exist); `on_error: invalid` drops unscored completions, and a group missing any completion is dropped from both arms.

## Review fixes (2026-12-07, Astra findings)

These rounds are history: each entry says what changed then. Where an entry names the lookup turn or a tool schema, that
machinery was removed on 2026-12-09 (see the decision at the end of this file).

- Collector: sampling asks `chat_template_kwargs: {"enable_thinking": false}` and refuses returned reasoning; a run with no usable group exits non-zero; resume is bound to `<out>.manifest.json` (case IDs, prompt hashes, model, `--revision`, seed, sampling) and a mismatch exits 2.
- The image clears the `vllm serve` ENTRYPOINT. (At the time the server also carried a tool parser for the forced lookup call; it no longer does.)
- `merge` matches White Circle rows by transcript hash, requires a unique train-split case whose prompt equals the rollout's user turn, records `group_size` and `unequal_reward_groups`, and exits non-zero with no arm files when nothing is kept.
- `report_to: none` in both configs. The pilot copy of the config (modal `--pilot`) sets `warmup_steps: 0`; the real run kept 10 (since 2026-12-11: `warmup_steps: 3` and `eval_steps: 31`, for a one-epoch run of 1,000 groups, about 62 steps). The train step refuses an arm with no unequal-reward group.
- **One-policy pilot condition:** the score step is told how many policies the run expects (`--policies`, now default 2) and refuses a `score_wc.yaml` with placeholders or another count. Trimming the aggregation list does not deactivate a policy server-side (the scorer applies no policy filter), so for a one-policy pilot deactivate the other policies in the White Circle environment first and check active membership there before scoring. Not checkable offline.
- The score step runs the scorer in batches of 32 and caches each; `--revision` (immutable V2 checkpoint id) is required for the rollouts step.
- Scoring: cached by transcript hash + policy config; the scorer runs on unresolved rows only. Halo's scalar adapter still drops per-policy flags and usage; the cache stores what the scorer writes.
- Policies: the literal-presence check applies to canonical provision IDs and quoted spans only; free clause slugs are judged through the quoted span. The policy text changed, so recreate the policies and copy the new IDs.

## Review fixes, round 2 (2026-12-07, Astra)

- **Scoring (H3):** per-pair meaning checks before assignment (see `task_score.py` above); tests in `tests/test_task_score_meaning.py` (equivalent edit scores; opposite, worsening, other-clause, empty-evidence and unrelated-question answers do not).
- **Config check (H1):** `score_wc.yaml` is parsed; a placeholder in a comment no longer rejects a filled file (`tests/test_wc_cache.py`).
- **Scoring image (H2):** the CPU `score` function runs on the released Halo image (it carries the whitecircle extra); nothing is pip-installed.
- **Rollout image:** Halo's `vllm-0.32.0` image pinned by digest (`sha256:d52223…`), the image that served the V1/V2 evaluation and the V2 pilot; nothing is pip-installed. The train image is now blackwell-1.3.0 pinned by digest (`sha256:8281879…`), the image SFT V2 trained on.
- **Lengths (M1-M3):** Halo's own renderer and prompt/completion split; the completion cap is enforced and groups are dropped from both arms.
- **Provenance (M4, M5):** `--revision` is required, the manifest records the digest of the mounted export (`--model-dir`), the prompt hashes and the case file digest; `merge` requires `--cases-sha256` and checks it against the file and the rollouts' manifest.
- **White Circle (M6, M7):** per-completion cache (partial results combine, extra per-completion lists are kept); `--active-policies` must equal `--policies`, and the cache key covers it. The server-side count is still the operator's attestation.
- **Training guard (M8, M9):** `arm_guard.py` assumes the worst case for the held-out groups and the DP trimming (7 groups on 8 ranks train 24 of 28 rows) and refuses an arm that could have no unequal group; after training the step compares the newest checkpoint with the V2 export and fails when nothing changed.
- **Merge output (M10):** staged and swapped in by one directory rename; with nothing kept the old pair stays and `<out-dir>.report.failed.json` is written.

Still needs a real run: the Modal image, White Circle scoring and policy calibration, the parameter-change check below, and GPU memory at the prompt cap (the [memory test](#memory-test)).

**Parameter-change check (pilot, CPU):** automated. After `torchrun`, `cpu_checks("params")` compares the newest `checkpoint-*` with the V2 export tensor by tensor (`param_check.require_change`) and exits non-zero on a missing key, a changed shape, a non-finite tensor or no changed tensor; with 8 groups and no warmup the pilot is one optimizer step, so a bit-identical export means the step did not run. Its output format on a real 8-rank EP run (sharded or DCP checkpoint) is unverified: if `latest_checkpoint` finds no safetensors, the step fails and says so.

## Review fixes, round 3 (2026-12-07, Astra)

- **Scoring (H1-H3, M1):** numbers/units/comparator direction/negation (English and Portuguese), evidence IDs or a passage at the gold's locus, questions that target the missing fact, and the gold's own replacement wording accepted at its locus (`tests/test_task_score_round3.py`).
- **Publication (H4, M3):** the merge owns a groups root with immutable generations and one atomic `CURRENT`; foreign files are never removed (`tests/test_build_groups_round3.py`).
- **Provenance (H5, M2):** every export byte is hashed; the digest travels manifest -> merge -> report -> train step, where it is recomputed; production merge requires manifest, release record and export directory.
- **White Circle cache (M4, M5):** versioned lines, a clear refusal of the round-2 format, aligned per-completion lists; Halo's scalar reduction is documented, not patched.
- **Guards (M6, M7):** sampler-geometry model for the arm guard; index-based checkpoint reading in `param_check`.
- **Smoke checks (M8-M10):** see `local_smoke/README.md`.

## Review fixes, round 4 (2026-12-07, Astra)

- **Scoring (H1-H5, M7, M8):** exact quantity/negation facts, exact evidence rules and a 50% question rule (see `task_score.py` above); tests in `tests/test_task_score_round4.py`.
- **Train (6, 10):** `train_attempt.py`: a production train requires `report.verified is True`; every attempt trains into its own fresh directory and `generation.json` is written after the arm guard passes, naming the generation and (after the run) the attempt's checkpoint (`tests/test_build_groups_round4.py`).
- **Provenance (9, 11, M2):** the collector records `rollouts_sha256` (content digest) in the manifest on every run and resume; a production merge requires it and recomputes it; the generation id is recomputed from content on every read and a re-merge compares staged hashes with an existing generation; the expected train digest comes from the release's `SHA256SUMS` (`--release-sums`).
- **Smoke (12):** `tests/test_local_smoke_checks.py` resolves the launcher's layout (`$WORK/tiny` tokenizer, `$WORK/arms/CURRENT` through `resolve_generation`); on a work dir from an older launcher it skips with a stated reason. M4 is documented above as a known limit.

## Review fixes, round 5 (2026-12-07, Astra)

- **#1 Train output dir:** `generation.json` was inside Halo's `output_dir`, so Halo's guard (`halo/entrypoints/run_setup.py` `_validate_output_dir`) aborted both arms. It now sits in `<attempt>/`, Halo trains into `<attempt>/out` (`train_attempt.output_dir`). `tests/test_round5.py` runs Halo's own `_validate_output_dir` on the prepared dir. Audit: no other write into a Halo output dir before torchrun in `rl/modal_app.py` (the config is `/tmp/...yaml`); `sft/modal_app.py` writes `config.yaml`, `RUN.json` and the memory test's `torchrun.log` into the attempt directory beside `run_dir`, none inside it (not edited).
- **#2/#3 Facts on the clause, #4 negation, #5 business days, #6 evidence window, #7 `%` restated:** see `task_score.py` above (`tests/test_round5.py`). Not changed: the question threshold is lexical (accepted), M5 legacy caches need rescoring (accepted).
- **#8 Resume:** `collect_rollouts.run` checks the existing rows against the recorded `rollouts_sha256` before appending and refuses an edited file (`ManifestMismatch`); the digest is dropped from the manifest while a run is in progress and recorded again at its end, so the rows of a run killed mid-way cannot be verified (documented limit) and are not refused.
- **#9 Tool schema:** `build_groups.py merge` compared the manifest's tool-schema digest and refused a mismatch. Removed on 2026-12-09 with the tool schema itself.
- **#12 Smoke test:** `tests/test_local_smoke_checks.py` reads `FT_SMOKE_WORK`, else `WORK`, else the default.

## Decision of 2026-12-09: single-turn RL, LoRA, 8xB200

The V2 pilot failed because the forced lookup call was truncated at its 512-token cap and because V2 never saw a tool
call in SFT. The fix is to drop the turn, not to lengthen it: the rollout is the SFT/eval prompt alone, four sampled
answers, reward on the final JSON. `lookup_tool.py`, its tests, `NoLookupCall`, the lookup packets and the tool-schema
digest are gone; the arm rows are `{prompt, completions, rewards}` and the configs declare no tool column.

The arms now train LoRA copied from the SFT recipe (`use_peft`, r 32, alpha 64, the same targets,
`merge_expert_lora_on_save`) on one 8xB200 node with the blackwell-1.3.0 image; the prompt cap is 92,160, the row length
SFT measured there. Rollouts run on one H100 with the eval's serve flags. White Circle keeps one policy (approval
despite an unresolved required fact; the invented-citation check moved to `citations.py` on 2026-12-09), and `longest_ids.py` plus the
[memory test](#memory-test) check the cap before the first real run.

## Reward research (2026-12-10) and the V2 gate (V5)

V2's full-pool rollouts showed that the task score gives a learning signal in only 15% of groups. The scripts behind the reward decision are in [`research/rl-reward-2026-12-10/`](research/rl-reward-2026-12-10/README.md). The first attempt then failed in selection, not in the formula: `select_groups.py --top` ranked the `approvable` and `insufficient_information` blocks first, so 500 slots per country filled up and no `not_approvable` group was trained. V5 fixes the pipeline end to end:

- **Reward gate:** an answer earns nothing unless it parses, predicts the gold verdict and is consistent with its findings (`soft_reward.consistent`).
- **Arm A:** under that gate, 0.3 + 0.7 × soft finding F1, with V3 credits 0 / 0.10 / 0.35 / 1 (`FORMULA = "v3"`) and L3 additionally gated on `task_score.is_grounded`.
- **Arm B:** under the same gate, 0.30 × (1 − 0.33 × w) + 0.70 × soft × (1 − 0.7 × w), with `w` the flagged share of the answer's applicable White Circle policies. At `w = 0` it equals arm A, so an A-vs-B difference is a White Circle difference and nothing else; the range is [0.201, 1.0] and it never goes negative.
- **Selection:** `select_stratified` spends a per-country verdict quota (55% / 30% / 15% by default) by arm A's spread, seeded and deterministic per (seed, country, verdict), one case per `source_sha256` with a pick removing its sibling versions at once; it raises on a short bucket or a verdict share under the minimum instead of silently skewing the round. The run selects 96 groups per country (192 in all, BR and US), and `selection.json` records the per-version counts.
- **Gate:** `preflight_gate.py` re-prices the selection on CPU and checks identity, verdict shares, the reward/advantage ordering and the arm divergence before a GPU hour is spent.

Both formulas are implemented in `soft_reward.py` and priced by `build_groups.py merge`; `select_groups.py` selects the groups and `preflight_gate.py` gates them. `task_score.py` stays the evaluation metric.

## CPU preflight and the Modal CPU function

The JSON guards, export-digest check (before training) and parameter-change check (after it) no longer run inside the
8xB200 `train` container: `modal_app.cpu_checks` is a GPU-less Modal function on the same `ft-rl` Volume, with
`memory=32768` for `param_check`'s streaming (keys grouped by shard, at most one open handle per side, `torch.result_type`
promotion on dtype mismatch), and the local entrypoint calls it around `train`. `cpu_checks("export")` fails fast on an
unverified report, a stale reward spec, a wrong generation id, a cap mismatch, an arm the guard refuses or a save plan
that drops/rotates out a checkpoint before hashing the ~60 GB export or booting a GPU container. `cpu_checks("params")`
runs `require_change` (or `require_finite` under `--pilot --memtest`) before binding the checkpoint in `generation.json`
and committing. `rollouts`, `groups_generation`, `cpu_checks` and `train` all begin with `volume.reload()`, so a warm
container never reads a stale snapshot, and `train` commits in `try/finally` so logs survive crashes.
`REPO_IGNORE` keeps `.env`, `.env.*` and caches (including nested `**/.env` and `**/.env.*`) off the image.

Run the gate locally after the merge:

```bash
python $R/preflight_gate.py --rollouts rollouts.jsonl --cases "$SNAPSHOT/train.jsonl" \
  --flags wc-flag-rows.jsonl --selected sel/selected.txt --groups-dir groups --out gate.json
```

`gate.json` lists every check with `name`, `passed` and `value`; the command exits 0 only when all of them pass.
