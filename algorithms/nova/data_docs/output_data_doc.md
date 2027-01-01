# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded.jsonl` | Stage 1 snapshot of instruction rows |
| `sampled.jsonl` | Rows plus the `response` sample list |
| `icp.jsonl` | Rows plus `ConScore` |
| `sei.jsonl` | Cluster ids, gold-match flags, and `semantic_score` |
| `familiarity_ranked.jsonl` | Rows sorted by familiarity |
| `quality_ranked.jsonl` | Rows with LLM quality scores |
| `ranked.jsonl` | Mixed familiarity / quality ranks |
| `final.jsonl` | Kept rows after `keep_ratio` |
| `run_summary.json` | Row count, sampling, keep ratio, kept ids, model |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Row id |
| `instruction` / `input` / `output` | string | Original instruction fields |
| `familiarity` | float | `semantic_score / inconsistency` |
| `quality` | float | LLM quality score in `[0, 5]` |
| `familiarity_rank` / `quality_rank` | int | 1-based ranks |
| `order_index` | float | Mean of the two ranks; lower is better |
