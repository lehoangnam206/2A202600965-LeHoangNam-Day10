# Data Corruption Impact Report

## Evaluation Comparison
| Run | Samples | Retrieval Hit Rate | Mean Token F1 | Judge Accuracy | Mean Judge Score | Ragas |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| baseline | 16 | 1.000 | 1.000 | 1.000 | 5.000 | skipped |
| corrupted | 16 | 0.500 | 0.392 | 0.375 | 2.500 | skipped |
| repaired | 16 | 1.000 | 1.000 | 1.000 | 5.000 | skipped |

## Metric Deltas
| Metric | Corrupted - Baseline | Repaired - Baseline |
| --- | ---: | ---: |
| retrieval_hit_rate | -0.500 | +0.000 |
| mean_token_f1 | -0.608 | +0.000 |
| judge_accuracy | -0.625 | +0.000 |
| mean_judge_score | -2.500 | +0.000 |

## Corrupted Data Quality
- Success: no
- Failed checks: 3
- Fresh: no
- Stale rows: 2/23

## Repaired Data Quality
- Success: yes
- Failed checks: 0
- Fresh: yes
- Stale rows: 0/23

## Summary
- Corruption should reduce retrieval or answer quality because recent records are removed, summaries are damaged, titles are truncated, stale dates are injected, and duplicate IDs are added.
- Repair rebuilds the clean dataset from raw records and should recover the baseline quality profile.
