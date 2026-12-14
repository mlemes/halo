# How we built the Gemma review tasks

## Reproduce the training demonstrations

Use Python 3.12 with UTF-8 and the extracted Hugging Face dataset. Run this command from the folder containing this README. It uses the standard library and makes no network calls.

```bash
python rebuild.py /path/to/dataset --write-to /tmp/rebuilt-train.jsonl
```

The output path must be new. Omit `--write-to` for an in-memory check. The script reconstructs 522 conversations from `sft/cases.jsonl`, the filings and rules in `sft/docs`, and the search environment in `tools_mt.py`. It compares the result with `sft/train.jsonl` byte for byte. The expected SHA-256 is `0981304a1d3b6d5a45b464a3fc83519991fc6d4743b1fdfe90aaece2f1d50ca4`. It also checks the 60 RL starts, the 100 development requests, the reference passages and the separation of normalized requests and filing IDs between splits.

We used the reviewed filing quote and rule to construct a search query for each demonstration. We ranked words by context and rarity, tested several query lengths and replayed each search and read. We shuffled the search results deterministically and randomized which document came first with seed 428. The last turn gives the reviewed decision and explanation. During rollout and evaluation, the model sees a request, simulated records and the results of its own actions. Keep the answer keys, case selectors and demonstration search terms out of that prompt.

## Where the cases came from

1. We selected original Brazilian documents from the source corpus training partition. We kept the fund rules and the applicable excerpts of CVM Resolution 175 together. We treated those texts as effective on August 18, 2026 for this exercise. The requests and operational records are fictional.
2. We mapped 21 topics to filing patterns and regulation IDs. `scenarios.py` contains the packet builders, Portuguese prompts, request parameters, checks and answer filters. We masked common identifiers before generation. We used OpenRouter with `openai/gpt-6-luna` to propose scenarios before assigning labels.
3. We built the development benchmark first. Luna wrote 300 candidates. Codex with `gpt-6-astra` solved and audited cases in separate calls. We rejected unsupported or trivial cases. The selection program capped each fund family at one case. Review classified 42 cases as requiring substantial use of both sources and 58 where one source may suffice with the records. We used this set throughout development.
4. We excluded the development families, source filings and matching filing text from the training pool. Luna drafted up to four distinct requests per packet. Follow-up waves varied the available records and provided examples to avoid repeating. Separate Luna calls solved the screened proposals and then solved them again without the first decisions. We kept agreement, verified the filing quotation and rule ID, and filtered near duplicates against other candidates and development cases. Same-model reviews can share errors.
5. The first pool contained 6,252 proposals. The checks retained 2,157 before deduplication and 2,096 after it. A family split allocated 1,632 to the SFT pool and 464 to the RL pool. Within each topic and fund category we selected equal counts of PROCEED, INTERVENE and ASK. The selected 522 SFT cases span 82 families and 20 topics, with 174 cases per decision.
6. A further 2,068 proposals used RL families. We combined eligible candidates with the RL pool, excluded pilot requests and used integer programming to balance decisions within topic and category and across generation waves. From 270 eligible requests we used seed 428 to draw 20 per decision. The release contains the 60 we used in their recorded order in `starts.json`. See `selected_starts` for the original sampling rule.
7. The frozen Gemma 4 E4B IT SFT checkpoint sampled four attempts per start. We used the 44 groups where every attempt passed the action checks and the group included both correct and incorrect decisions. White Circle scored all 176 trajectories in these groups. The matched control used the same trajectories. See the training and replay code in the parent directory.

## Generation interfaces and limits

The scripts are adapted from the run. They omit credentials, launch scripts, caches and transport code. The source packet builders accept a mapping of source IDs to metadata and a directory of raw source texts keyed by hash. Training packet selection also takes development metadata and prior packet exclusions. For a training packet, `run_packet(i, pack, inv, complete, avoid)` builds the requests and initial reviews. Supply a callback that accepts a request dictionary and returns decoded JSON, and provide prior requests to avoid for follow-up waves. Pass those results to `accept` with the original normalized filing and rule text. The callback can use recorded outputs. There is no default remote provider. The development prompt, review and audit templates are separate.

`selection.py` contains the original numerical filters and selectors adapted to in-memory inputs. It uses NumPy, SciPy and scikit-learn. For supervised selection call `dedup` on accepted rows and development requests, then `split` with the prior pilot families, then `balanced` on the ordered rows. For RL call `clean` with the new rows, development requests, assigned master rows and prior pilot IDs, then `select_rl`. Rebuilding the released training file does not need those dependencies.

We verified the reconstructed generation request hashes for all 300 development packets, 1,568 of 1,592 initial training packets and all 517 RL expansion packets. We could not match the exact request payload for the first 24 pilot packets. One selected demonstration comes from those packets. The released inputs reproduce it exactly. The upstream draft pools, rejected outputs and model services are outside the deterministic replay. A fresh model call can generate different text. The public release documents a privacy edit to one development source in `redactions.json`. These are model-reviewed research scenarios, with no independent human legal review or time-based holdout.
