# Partial-credit reward: spread on the full V2 rollouts

8404 cases, 33616 answers.

Sanity: answers with right verdict where 2*L4/total != task score: 0

| Variant | Mean | Groups with spread | Share | Spread >= 0.1 | Mean spread (if >0) |
|---|---|---|---|---|---|
| task | 0.034 | 1254 | 15% | 1254 | 0.611 |
| verdict | 0.707 | 3954 | 47% | 3954 | 1.000 |
| soft | 0.267 | 7954 | 95% | 7470 | 0.359 |
| soft_type | 0.236 | 7953 | 95% | 7501 | 0.356 |
| mix | 0.399 | 7975 | 95% | 7107 | 0.392 |
| mix_type | 0.377 | 7974 | 95% | 7111 | 0.392 |
| gated | 0.246 | 7489 | 89% | 7092 | 0.362 |

Matched pairs by deepest level (L1 type, L2 clause/lenient, L3 strict fteval, L4 today's match):

| L1 | L2 | L3 | L4 |
|---|---|---|---|
| 23409 | 5092 | 14873 | 1354 |

Groups with spread by version (task vs mix):

| Version | Cases | task | mix | mix_type |
|---|---|---|---|---|
| 0 original | 1017 | 20% | 90% | 90% |
| 1 viola_norma | 792 | 11% | 99% | 98% |
| 2 contradiz_documento | 746 | 6% | 98% | 98% |
| 3 reescrita_inofensiva | 916 | 21% | 90% | 90% |
| 4 falso_alarme | 818 | 18% | 89% | 89% |
| 5 falta_documento | 778 | 22% | 96% | 95% |
| 6 falta_fato | 718 | 8% | 95% | 95% |
| 7 combination_7 | 583 | 12% | 99% | 99% |
| 8 combination_8 | 550 | 10% | 98% | 98% |
| 9 combination_9 | 544 | 22% | 99% | 99% |
| 10 combination_10 | 686 | 10% | 98% | 98% |
| 11 combination_11 | 256 | 11% | 100% | 99% |

Groups with spread by country (task vs mix):

| Country | Cases | task | mix |
|---|---|---|---|
| BR | 5299 | 14% | 97% |
| US | 3105 | 16% | 92% |

Clean cases (gold has no findings): mean soft of answers with 0 findings vs >= 1 finding: 1.00 vs 0.00
Mean mix: verdict right 0.543, verdict wrong 0.050
Predicted finding count (6 = 6+): 0:4448, 1:8232, 2:8585, 3:6272, 4:3497, 5:1637, 6:945
