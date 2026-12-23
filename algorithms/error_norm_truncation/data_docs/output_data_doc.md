# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `scores.jsonl` | Every input row plus parsed `error_norm` |
| `kept.jsonl` | Rows not in the truncated top fraction |
| `filtered.jsonl` | Truncated rows (`decision: truncate`) |
| `run_summary.json` | `docs`, `kept`, `dropped` |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

## `scores.jsonl` / `kept.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Input id |
| `context` | string | Input context |
| `target` | string | Input target |
| `error_norm` | float | Parsed LLM noise score from `ERROR: <n>` (not clamped), or `0.5` if the reply did not match |

## `filtered.jsonl`

Same fields as `scores.jsonl`, plus:

| Field | Type | Description |
|-------|------|-------------|
| `decision` | string | Always `truncate` |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `docs` | int | Input row count |
| `kept` | int | Rows written to `kept.jsonl` |
| `dropped` | int | Rows written to `filtered.jsonl` |
