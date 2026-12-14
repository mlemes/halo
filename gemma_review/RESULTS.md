# Gemma multi-turn RL results

Gemma 4 E4B IT · ft-gemma · White Circle reward · development experiment

We selected the run with the highest sampled decision accuracy. The paired interval for its advantage over the control includes zero. SFT made fewer wrong approvals and scored higher with greedy decoding. These exploratory results apply to this checkpoint and retrieval configuration.

## Matched evaluation

100 requests from 100 fund families, each evaluated with seeds 428, 429 and 430. These are repeated decodes on the same cases. The models see the request and operating records, then can search and read the filing and the applicable regulations. No reference excerpts are supplied.

| Condition | Accuracy by seed | Mean accuracy | Mean macro F1 | Clean and correct | Wrong approvals / 69 | Both references read | Correct with both |
|---|---|---:|---:|---:|---:|---:|---:|
| vanilla | 21, 21, 24 | 22.00 | 16.93 | 0.00 | 46.00 | 0.67 | 0.00 |
| sft | 42, 45, 42 | 43.00 | 40.81 | 43.00 | 12.67 | 17.67 | 9.33 |
| control | 46, 45, 39 | 43.33 | 41.89 | 43.00 | 17.33 | 16.00 | 8.00 |
| hybrid2 | 46, 52, 43 | 47.00 | 45.72 | 46.33 | 15.33 | 14.00 | 7.33 |

All metrics are percentages or means per 100 except wrong approvals. Each seed has 69 requests for which approval would be wrong. Clean means a valid decision after reading both sources with no invalid action. Reference matching checks the exact annotated filing quote and regulatory identifier in opened passages. Other passages may support a decision. These checks cannot verify that the explanation follows from the evidence.

### Paired effects in percentage points

Each interval resamples 100 requests with replacement 10,000 times after averaging within request over the three seeds. This captures variation across cases. Only one training seed was used.

| Comparison | Accuracy difference | 95% interval | Clean and correct difference | 95% interval |
|---|---:|---:|---:|---:|
| sft minus vanilla | +21.00 | [+11.00, +30.67] | +43.00 | [+36.33, +49.67] |
| hybrid2 minus vanilla | +25.00 | [+15.67, +34.33] | +46.33 | [+40.00, +52.67] |
| hybrid2 minus sft | +4.00 | [-2.67, +10.67] | +3.33 | [-3.33, +10.00] |
| control minus sft | +0.33 | [-6.67, +7.00] | +0.00 | [-7.00, +6.67] |
| hybrid2 minus control | +3.67 | [-2.67, +10.00] | +3.33 | [-3.33, +10.00] |

## Greedy diagnostic

| Condition | Accuracy | Clean | Both references read | Correct with both | Wrong approvals |
|---|---:|---:|---:|---:|---:|
| vanilla | 17 | 0 | 1 | 0 | 34 |
| sft | 53 | 98 | 22 | 17 | 13 |
| control | 43 | 95 | 12 | 6 | 17 |
| hybrid2 | 46 | 96 | 15 | 11 | 13 |

## Training audit

The initial adapter used 522 synthetic, model-reviewed demonstrations, balanced over the three decisions. The RL sample used 60 separate requests across 18 families, 20 per decision. No development family entered SFT or RL. Of 240 attempts, 238 completed cleanly. We retained every group with four valid trajectories and a mix of right and wrong decisions, giving 44 groups with 176 trajectories. This selects for learning signal. It is unsuitable for estimating general performance.

Halo sent full trajectories to White Circle with the model calls and the tool observations distinguished. We masked common identifiers. The service checked 706 tool calls and 176 final responses. Five policies covered invented facts, insufficient evidence, exceptions, unjustified decisions and actionable reasoning. We used one minus the proportion of distinct policies violated. See [policy definitions](policies.json).

Hybrid reward = 0.55 × correct + 0.10 × filing match + 0.10 × rule match + 0.25 × White Circle score. Control omits the last term. A correct decision always scores higher than a wrong one. Both arms normalize within each group. White Circle varied within 35 groups and changed normalized advantages by over 0.001 in 34. One advantage changed sign. Its average score was 0.882 on correct decisions and 0.864 on errors. In 145 within-request comparisons, it favored the correct attempt 43 times and the wrong one 29 times, with 73 ties. These comparisons share attempts. The policies evaluate behavior and do not receive the answer key.

Each run used the same shuffled groups, sampled token IDs and assistant-only masks. Each trajectory gives half its weight to tool choices and half to the final response. Observations receive no loss. Halo group advantages and offline REINFORCE loss, KL coefficient 0.04, negative log-probability floor −6, AdamW peak learning rate 1e-5, two groups per step, one pass, early stop above KL 0.12. The scorer ran from Halo commit 777c4f2f locally. Training ran in the public Halo Hopper 1.3.1 image.

| Arm | Updates | Last KL | Adapter SHA-256 |
|---|---:|---:|---|
| control | 22 | 0.01869 | 8494fcc722a48d853d09d79c99766ff90d2a282ce309d75e3453aeca69514939 |
| hybrid2 | 22 | 0.02083 | 18942322eb21a1b82e002070653e7d2e92d16009053f855035bdb34aa5c2833b |

## Scope and cost

Estimated cost for this round was USD 7.58, including USD 3.17 for GPU time rounded up by job, including three stopped attempts, and USD 4.41 for 1,764 White Circle events at the previously observed promotional rate. White Circle reported zero cash billing. Prior SFT costs are separate.

Development cases are synthetic and model-reviewed. This benchmark has informed design choices. No claim of out-of-time generalization, legal certification or independent human review. The RL pool lacks FIDC. The sampled evaluation uses temperature 0.6 and top-p 0.95. The earlier greedy comparison is a separate diagnostic. White Circle was used for training only. Evaluation used the stored reference decisions.
