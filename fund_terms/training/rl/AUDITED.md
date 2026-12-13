# Audited RL dataset

The [targeted V6 scoring run](../../results/targeted-v6.md) used the two new policies. No reward changed. Its 96 × 8 dataset uses separate checks from the historical four-answer workflow below.

**December 13 update.** [Live calibration](../../results/v6-white-circle.md) failed twice. The revised policies changed normalized advantages on four of 192 prompts. Only three Brazilian and zero US prompts qualified for comparison. The approved GPU estimate is $71 for both pilots and both full runs. No V6 RL GPU time was used.

The [frozen answers](../../results/rl-v6-signal.md) rule out the planned full comparison. Even if the policy could flag any answer, Brazil could supply at most 12 of the required 16 comparisons. Neither V6 RL arm ran.

## Offline policy redesign

Training remains on hold. These commands inspect the frozen V6 training answers on CPU. They never call White Circle, deploy policies, write training data or launch jobs. The original three-policy recipes and their receipts stay separate.

### Prepare the blind audit

Run from the private repository root in the Halo 1.3.0 environment. Set `TRAIN` to [the 3,486-row SFT train.jsonl](https://huggingface.co/datasets/gambitech/fund-terms-review-sft-audited-3486/tree/73f53b42554826c7451a8137bd59b792b331b747) beginning with SHA-256 `e35e0faa`. It contains reference answers. The 384-prompt RL release beginning with `fb942fb7` contains only prompts. Set `DATA` to the directory with [the saved answers and manifest](https://huggingface.co/datasets/mlemes/ft-nemotron-v6-rollouts/tree/dbb461b4055d1a5115bba07b26c2e5fe0caf5cab). Choose a private directory outside the checkout for `WORK`. Use fresh output paths.

```bash
RL="$PWD/fund_terms/training/rl"
export PYTHONPATH="$PWD:$RL:$PWD/fund_terms/eval:$PWD/fund_terms/results"
RELEASE=(--train "$TRAIN" --rollouts "$DATA/rollouts.jsonl")
AUDIT_SHA=$(python3 "$RL/redesign.py" audit "${RELEASE[@]}" --out "$WORK/audit")
AUDIT=("${RELEASE[@]}" --audit "$WORK/audit" --audit-sha256 "$AUDIT_SHA")
python3 "$RL/redesign.py" review-context "${AUDIT[@]}" --out "$WORK/context.jsonl"
```

1. Give each of two independent bilingual reviewers only `audit/review/blind.jsonl` first. Each person assesses the full answer against the user message. It mixes all 181 correct-verdict zeroes on cases requiring action with all 26 credited answers on such cases. Random identifiers and order change on each export. Keep the same export throughout one review.
2. After that assessment, give both reviewers `context.jsonl` and the audit digest. They map each finding to its reference by index and digest, resolve ambiguous quotations and record their judgments separately. Neither file reveals the original score or rollout position. Never put references in policy messages. Keep the entire `private` directory, summary, raw decisions and completed review files away from other reviewers.
3. Use `python3 "$RL/redesign.py" adjudicate --help` for the JSONL fields. Judge a request or repair equivalent only if the fact, party, period and intended action agree. Shared keywords alone do not establish equivalence. Each reviewer submits one row per blind ID. A third independent bilingual reviewer resolves only disagreements and uncertain rows, with a reason. Omit `--resolutions` when both reviews agree throughout.

```bash
APPROVAL_SHA=$(python3 "$RL/redesign.py" adjudicate "${AUDIT[@]}" \
  --review-a "$WORK/a.jsonl" --review-b "$WORK/b.jsonl" \
  --resolutions "$WORK/resolutions.jsonl" --out "$WORK/approval.json")
APPROVED=("${AUDIT[@]}" --approval "$WORK/approval.json" --approval-sha256 "$APPROVAL_SHA")
python3 "$RL/redesign.py" replay "${APPROVED[@]}" --out "$WORK/ceiling.json"
```

The replay recomputes the approved training references from the two reviews and any resolutions. It checks literal claims against the complete filing or the cited rule, exempts proposals and routes uncertain attributions to review. Both arms use the same task score. Correct verdicts alone earn zero on cases requiring action. The replay checks all four completions and up to 16 flag patterns per prompt. Stop on unresolved evidence or fewer than 16 possible contrasts in either country. A contrast requires the normalized gap between correct verdicts to change by at least 0.25.

The permissive ceiling includes clean approvals. Read `possible_action` separately to see how many contrasts could involve a real problem. The replay stops if a bad answer outranks a good answer with the same verdict on the same filing. It lists every bad answer that still earns any credit under `unresolved_bad_positives`. Inspect those cases even when the preference check passes. If few zeroes were useful answers, improve the supervised examples and collect one new balanced set before retrying. Keep validation and test answers out of the variants.

### Compare wording and evidence

Use [the revised three checks](../../results/v6-white-circle-policy-2.json) as `old_original`. Compare them with [the proposed pair](config/redesign_policies.json) as `new_original` on identical messages. Compare vague OR irrelevant against unhelpful requests, unsupported findings against contradicted claims, and both unions. For `new_excerpt`, keep the proposed policy identities and change only the evidence selector.

The verifier accepts local records. A separate operator must check project isolation and the active condition in a dry run. Supply distinct environments, condition IDs and policy IDs for the old and new wording in that isolated project. Each check targets only the assistant and uses Halo's full conversation view. Record raw policy decisions, Halo's fraction passed and all metrics, ordered message events, retry times and costs. Use globally unique IDs such as a session ID joined with the event ID. Halo can reuse a local event ID on the next request. A score alone cannot prove event coverage or cost. Local hashes cannot authenticate a remote deployment or reviewer.

Use [the synthetic fixtures](tests/test_redesign_wc.py) for the exact record shapes. Build messages with `redesign_wc.build_request`. Supply whole-line spans as zero-based Unicode offsets with an exclusive end, exact text and an independent coverage review for each finding. Preserve both sides of a conflict, dated rules, printed clauses and the complete answer. If a malformed answer or an approval has no finding to select, the reviewer can specify `mode=full_source`, `reviewer`, `prompt_sha256` and `answer_sha256`. The report counts these separately. Use `redesign_wc.digest` for canonical JSON hashes.

The calibration input contains `identities`, `development`, `confirmation`, `selection_lock` and `budget`. Use training filings outside the 384-prompt pool. Include both short and long messages in each language. The report splits at 32,000 serialized UTF-8 bytes. Label natural answers and planted errors separately, including passes, omitted requests and literal errors. Lock the selector, identity digest, development digest and time before collecting confirmation answers. Use the chosen condition once on fresh cases and prompts. Include all three verdicts and rejections with missing information in each language.

```bash
python3 "$RL/redesign_calibration.py" --train "$TRAIN" --input "$WORK/calibration.json" \
  --expected-sha "$CALIBRATION_SHA" > "$WORK/calibration-report.json"
```

Supply the independently recorded SHA-256 of the input file. The report gives confusion counts and Wilson intervals. Each language needs 20 natural positives and 20 natural negatives for each policy and the union, with precision at least 90% and recall at least 80%. Planted controls count separately. Missing evidence, missing judgments or an exceeded event or cost budget block the comparison.

### Check influence and decide

Use `redesign_influence.py` only after replay and confirmation pass. Its private input records the chosen `condition`, a `budget` in events and micro-USD, and ordered `groups`. Each group has `case_id`, `answers_sha256` from `digest(group.answers)` and four `slots`. Each slot holds a `receipt` and an `excerpt`. Use a null excerpt for original evidence and two nulls for a blank answer. Include every nonblank answer, including malformed answers and those that scored zero.

```bash
(umask 077 && set -C && python3 -c 'import secrets, sys; sys.stdout.buffer.write(secrets.token_bytes(32))' > "$WORK/side.key")
INFLUENCE=("${APPROVED[@]}" --blind-key "$WORK/side.key"
  --calibration "$WORK/calibration.json" --calibration-sha256 "$CALIBRATION_SHA"
  --influence "$WORK/influence.json" --influence-sha256 "$INFLUENCE_SHA")
python3 "$RL/redesign_influence.py" "${INFLUENCE[@]}" --out "$WORK/pairs"
```

An incomplete review exits with status 2. Inspect `pairs/private/diagnostics.json` for actual contrasts, rank reversals and results without the question flag. B subtracts 0.20 once when either policy flags an answer, down to zero. Both arms keep all four responses and ties. Give the reviewer only `pairs/review/blind.jsonl` when 16 distinct prompts qualify per country. Votes map blind IDs to 0 or 1 for the preferred answer and −1 for a tie. The favored direction must win 24 of 32 votes, including 11 per country.

Repeat with the same private key, fresh output paths and `--votes` and `--plan` JSON files. The [offline gate](redesign_intervention.py) first takes matched `runs` to compute `plan_sha256`. Use that digest for independent `rehearsal` and `sponsor` receipts. Require at least 192 prompts in balanced blocks, identical inputs, weights, sampler, settings, seed and updates, successful reload, stable training and sufficient memory. Use pilot measurements to estimate the whole run. Keep the estimate within both sponsor credit and the explicit ceiling, with `paid_fallback` set to false. Training requires separate authorization.

For future validation, [redesign_decision.evaluate](redesign_decision.py) reads independently labeled final answers for SFT, A and B on the same fresh filings and seeds. It averages the fraction of gaps covered per filing and reports paired intervals by fund family and country. B needs a gain of at least five percentage points over A with a positive lower interval bound. False approvals on non-clean filings and false accusations on clean filings may each rise by at most one point against either comparator. Preserve mean strict finding F1 against SFT. Claim prevention only for an independently confirmed shortcut that rose from SFT to A and fell from A to B.

## Historical V6 recipes

Run from `fund_terms/training/rl` in the Halo 1.3.0 environment. Use the December 13 audited `train.jsonl` and the pinned `config/audited-pool.csv`. Each command takes the same prefix of one to eight 48-case blocks. Export writes the ordered case IDs and one exact user message per case.

```bash
python3 audited_rl.py export --train "$TRAIN" --blocks "$BLOCKS" --out "$WORK/prompts.jsonl"
```

After the audited SFT checkpoint is frozen and collection is authorized, set `REVISION` to its full commit or content hash. Set `EXPORT_SHA256` from the recorded `collect_rollouts.export_digest` of the exact local checkpoint export at `MODEL_DIR`. Set `MODEL` to the server's returned model ID for that export and `BASE_URL` to the OpenAI-compatible API root.

```bash
python3 audited_rl.py collect --train "$TRAIN" --blocks "$BLOCKS" \
  --prompts "$WORK/prompts.jsonl" --out "$WORK/rollouts.jsonl" \
  --model "$MODEL" --revision "$REVISION" --model-dir "$MODEL_DIR" \
  --export-sha256 "$EXPORT_SHA256" --base-url "$BASE_URL"
```

Collection sends one full user turn per request with seeds 42–45 in order, temperature 0.7 and top-p 0.95. Each response must carry the requested model ID, one assistant string and finish reason `stop`. If the server echoes a seed or revision, it must agree with the request or pin. The manifest records the requested seeds, local checkpoint identity and exact rollout file hash. The serving receipt must establish which weights and template the API actually loaded and that the backend honors sampling seeds. Before collection, rehearse the longest prompts against the configured server and verify full input token counts with the serving template. The collector measures Halo's training lengths before any request and again on the completed rows. Retry with the same arguments to reuse completed groups. The collector reserves 16 tokens for wrappers and rejects any truncation. The train split of [the frozen HF export](https://huggingface.co/datasets/gambitech/fund-terms-review-rl-audited-384/tree/d92498432bad1536e8bd3b9936d0d47d76e37229) reproduces the eight-block prompt file.

### Task score

Invalid answers and wrong verdicts earn zero. A correct clean approval earns one. Otherwise divide twice the sum of finding credits by the total number of predicted and reference findings. Use the best one-to-one assignment. Award 0.20 for location, another 0.40 for evidence and the final 0.40 for the exact action. A repeated finding increases the denominator. B subtracts 0.20 once if any policy flags the answer, with a floor of zero.

For each answer, choose a one-to-one pairing that maximizes the total score. Check the finding type first. Reject explanations containing double-quoted text absent from the supplied prompt and the reference repair. An explanation without quotes can still be wrong.

- **Printed clause ID.** Match that ID exactly. Reject unknown evidence IDs and rules. A proposed edit must quote text in both the document and the reference span. Matching document and rule ID sets earn evidence credit.
- **Unprinted clause ID.** In the first 192 prompts, 22 of 180 reference findings have the ID text somewhere in the filing. None has a bracketed marker. Treat other IDs as aliases. Require the reference rule set. For an edit, locate the exact span or a verbatim part at least 16 characters long covering at least half of it. For a question, require a cited provision, two shared content stems and a Dice overlap of at least 0.40 after removing rule terms. These checks establish location. Matching evidence sets earn evidence credit. An exact action with the exact target can also earn it when nonempty document aliases differ, except on internal contradictions. Exact reference answers are accepted directly.

For action credit, require the exact original edit span and the reference replacement, or the reference question. Normalize Unicode and whitespace. This undercounts useful paraphrases. Audit them separately. The scorer checks text and identifiers. It cannot establish legal correctness. The executable rules live in `fund_terms/training/rl/audited_score.py`.

### Policy scoring

Build 40 training examples with `audited_calibration.build`. Exclude all 384 RL IDs and duplicate prompts. Within each country choose ten short and ten long cases across 20 families. Families can overlap with RL. For each case, keep the reference answer and construct a vague question, an unrelated question and an accusation based on a fabricated quotation. Freeze the 160 answers before scoring. Verify raw receipts against each answer with `audited_wc.verify_receipts` before `audited_calibration.report`. Report Wilson intervals and all four counts per language and policy, including their union. These controlled examples test the policy wiring and selected failure modes. They do not estimate accuracy on natural answers.

Check the exact rollout file locally. Only add the second command after verifying the isolated project, deployment IDs, region, calibration report and sponsor budget. Live scoring consumes credits. Run in the Halo environment with the checkout root on PYTHONPATH.

```bash
WC=(--train "$TRAIN" --blocks "$BLOCKS" --rollouts "$WORK/rollouts.jsonl" --revision "$REVISION")
python3 audited_wc.py "${WC[@]}"
python3 audited_wc.py "${WC[@]}" --score --project "$PROJECT" --environment "$ENVIRONMENT" --region us \
  --calibration-sha256 "$CALIBRATION_SHA256" --policy-ids "$VAGUE" "$IRRELEVANT" "$UNSUPPORTED" --output "$WORK/wc.jsonl"
```

Keep the receipts directory beside the scores. Verify the calibration report and live policy text independently. The supplied hashes identify local inputs and cannot attest to a remote deployment. The policy view keeps full filing text because a clause ID may be an alias. Score distinct cited rule sets independently, combine flags by logical OR and deduct at most 0.20. Verify the context and false positives before any training.

The White Circle writer consumes the completed rollout file in order. Each output row has exactly `case_id`, `digest` and `flags`. Set `digest` with `audited_rl.rollout_digest(row)`, which hashes the entire rollout object using sorted, compact UTF-8 JSON. Set `flags` to four entries in completion order. Each nonblank answer needs exactly three Boolean fields named `vague`, `irrelevant` and `unsupported`. A whitespace-only or empty string needs a null entry and earns zero in both arms. Complete and verify all policy receipts before merging.

```bash
python3 audited_rl.py merge --train "$TRAIN" --blocks "$BLOCKS" \
  --rollouts "$WORK/rollouts.jsonl" --wc-scored "$WORK/wc.jsonl" --out-dir "$WORK/groups" \
  --model "$MODEL" --revision "$REVISION" --model-dir "$MODEL_DIR" \
  --export-sha256 "$EXPORT_SHA256"
```

Resolve `"$WORK/groups"` once with `build_groups.resolve_generation`. The generation contains `arm_a.jsonl`, `arm_b.jsonl` and `report.json`. Both arms preserve the full prompt, all four completions and the original order. Each row contains `prompt`, `completions` and `rewards`. The report records the ordered case IDs, pinned input hashes, country and verdict counts, policy coverage, Halo token counts and per-answer task scores. The two `paired_sha256` entries hash canonical JSONL after removing only `rewards`. `CURRENT` also records the actual file checksums. A failed merge leaves any previously published generation intact.

### Offline rehearsal and pilot

Run the checks on the main pair. The second command also exports a separate 48-group pilot containing the longest prompt. Keep the blind key and raw receipts private during review. Pass reviewers only blind.jsonl. The order key is created locally on the first invocation.

```bash
CHECK=(--train "$TRAIN" --blocks "$BLOCKS" --data "$WORK/groups" --model-dir "$MODEL_DIR" --revision "$REVISION" --blind-key "$WORK/blind.key")
python3 audited_preflight.py "${CHECK[@]}" --out "$WORK/review"
python3 audited_preflight.py "${CHECK[@]}" --make-pilot "$WORK/pilot-groups" --out "$WORK/pilot-review"
```

The launcher checks the generation, sampling, configuration, coverage and reward pins. Never launch on local fixtures. For the separate pilot, use the reviewed pilot generation and checks. Discard pilot weights. Verify each saved checkpoint independently. Review gradients, KL, memory, billing and reloads. The pilot proves memory coverage only for the same starting weights and training settings, with sufficient prompt, completion and combined token lengths. If coverage fails, a dedicated memory rehearsal remains necessary.

For full training, provide votes as a JSON object keyed by blind ID with values 0 or 1 for the chosen answer and -1 for a tie. Use the pilot checks file to identify the generation and config SHA-256 in the reload receipt, with a `reloaded` object containing Boolean results for `a` and `b`. For a separate rehearsal, pass `--memory-check` with the full generation, config SHA-256 and Boolean `longest_passed` and `reloaded` fields. Use actual verified results only.

```bash
python3 audited_preflight.py "${CHECK[@]}" --out "$WORK/final-review" --votes "$WORK/votes.json" \
  --pilot-data "$WORK/pilot-groups" --reloads "$WORK/reloads.json"
```

### Launch conditions

Keep the old V2 volume directory intact. Stage the audited export at `/vol/checkpoints/audited-export`, its paired groups under `/vol/rl/groups/<tag>` and the corresponding checks.json at `/vol/rl/checks/<generation>.json`. Use the audited Modal path only after separate sponsor, cost, safety and launch approval. The full comparison needs at least 192 prompts. A 48-prompt pilot uses the same command with `--pilot` and the pilot generation. The commands above never launch a GPU.

```bash
modal run modal_app.py --step train --audited --arm both --tag "$TAG" --generation "$GENERATION"
```

For evaluation set `finding_schema: audited_v1` in the evaluation configuration. The historical schema remains the default. Pin the new evaluation releases and models before using an external job. Score the same seeds for base, SFT, A and B. A policy benefit requires independent evaluation of fresh answers.

Use the pinned private checkpoint from [mlemes/ft-nemotron-sft-v6](https://huggingface.co/mlemes/ft-nemotron-sft-v6). Store the selected weights privately in [mlemes/ft-nemotron-rl-v6-a](https://huggingface.co/mlemes/ft-nemotron-rl-v6-a) for arm A and [mlemes/ft-nemotron-rl-v6-b](https://huggingface.co/mlemes/ft-nemotron-rl-v6-b) for arm B. Record the exact uploaded revisions before evaluation. Only models selected for later public release go under `gambitech`. Keep the personal repositories private.

### Sponsor routing

Use Brev for shared generation first, then for as many complete evaluation jobs as the remaining sponsor balance covers, including shutdown. Route the remainder to HF Jobs only after checking the billed account, audited model and data pins, sponsor credits and job timeout. Record every hardware and provider choice. No paid fallback. SFT and RL training remain on the reviewed eight-B200 configuration.
