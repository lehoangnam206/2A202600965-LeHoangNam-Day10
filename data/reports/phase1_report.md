# Day 10 Phase 1 Baseline Report

## Source
- Source: Crossref REST API
- Query: `agentic retrieval augmented generation large language model`
- Filter: `from-pub-date:2025-12-12,has-abstract:true`
- Raw records: 23
- Clean records: 23

## Evaluation Metrics
| Run | Samples | Retrieval Hit Rate | Mean Token F1 | Judge Accuracy | Mean Judge Score | Ragas |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| baseline | 16 | 1.000 | 1.000 | 1.000 | 5.000 | skipped |

## Data Quality
- Success: yes
- Passed checks: 9/9
- Failed checks: 0

## Freshness
- Fresh: yes
- Latest published: 2026-06-02
- Oldest published: 2025-12-19
- Stale rows: 0/23

## Artifact Paths
- Raw response: `C:\Users\naml4\Day-10-Data-Pipeline-Data-Observability\data\raw\crossref_response.json`
- Raw records: `C:\Users\naml4\Day-10-Data-Pipeline-Data-Observability\data\raw\crossref_records.json`
- Clean dataset: `C:\Users\naml4\Day-10-Data-Pipeline-Data-Observability\data\clean\papers_clean.csv`
- Evaluation set: `C:\Users\naml4\Day-10-Data-Pipeline-Data-Observability\data\eval\test_set.json`
