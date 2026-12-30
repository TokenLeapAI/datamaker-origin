Each run writes `io_data/output_data/run-<timestamp>/`.

- `loaded_docs.jsonl`, `extracted.jsonl`
- `lang_decisions.jsonl`, `english_docs.jsonl`
- `dedup_decisions.jsonl`, `deduped.jsonl`
- `quality_scores.jsonl`, `bucketed.jsonl`
- `heuristic_decisions.jsonl`, `filtered.jsonl`
- `synthetic_raw.jsonl`, `synthetic_clean.jsonl`
- `final.jsonl`, `run_summary.json`, `run.log`

`final.jsonl` mixes retained real documents with cleaned synthetic records.
