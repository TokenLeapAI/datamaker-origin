# Output data

| File | Contents |
|------|----------|
| loaded_docs.jsonl | Input documents |
| sampled_docs.jsonl | After source sampling |
| filter_decisions.jsonl | Heuristic and dedup decisions |
| heuristic_docs.jsonl | Documents kept after heuristics |
| domain_labels.jsonl | Domain classification results |
| hss_docs.jsonl | Documents in the 14 HSS domains |
| quality_scores.jsonl | Rubric scores and weighted totals |
| seed_candidates.jsonl | Documents passing seed thresholds |
| refined_raw.jsonl | Refined texts |
| judge_scores.jsonl | Refinement judge scores |
| seed_docs.jsonl | Curated seed documents |
| instructions.jsonl | Reverse instructions and personas |
| reverse_answers.jsonl | Answers without the seed document |
| qa_checks.jsonl | Alignment decisions |
| aligned_pairs.jsonl | Pairs that passed QA |
| final.jsonl | Teacher-forced SFT pairs |
| run_summary.json | Counts |
| run.log | Stage logs |
