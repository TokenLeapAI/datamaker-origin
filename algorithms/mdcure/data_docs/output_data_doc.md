# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_clusters.jsonl` | Stage 1 snapshot of clusters |
| `snippet_pairs.jsonl` | Selected cross-document snippets, context windows, and alignment score |
| `generated_raw.jsonl` | Raw model outputs per pair and template |
| `parsed.jsonl` | Parsed instruction-answer rows that passed the snippet / empty filter |
| `scored.jsonl` | Parsed rows plus six scores and the weighted score |
| `final.jsonl` | Top `keep_top` scored rows |
| `run_summary.json` | Cluster, pair, generate, parse, score, and final counts |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Parsed candidate id (`g1`, `g2`, …) |
| `cluster_id` | string | Source cluster |
| `prompt_num` | string | Template id |
| `context` | string | Concatenated cluster documents |
| `instruction` / `answer` | string | Parsed pair; templates `A`–`F` may append a length direction |
| `six_scores` | float[] | Scores in criterion order |
| `score` | float | Weighted score |
| `raw` / `score_raw` | string | Generator and scorer text |
