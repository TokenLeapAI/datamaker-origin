# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_docs.jsonl` | Copied inputs |
| `d_ref.jsonl` | Reference subset |
| `ref_priors.json` | Unigram log-priors |
| `scores.jsonl` | Per-doc teacher/ref/reward |
| `kept.jsonl` | Selected refined corpus |
| `filtered.jsonl` | Excluded docs + reason |
| `run_summary.json` | Counts + artifact index |
| `run.log` | Stage logs |
