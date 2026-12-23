# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded.jsonl` | Copy of the input passages |
| `prepared.jsonl` | Passages with at least 8 whitespace tokens |
| `filtered.jsonl` | Dropped QA attempts with a `reason` |
| `kept.jsonl` | QA pairs that passed parse, length, faithfulness, and quality |
| `run_summary.json` | `docs`, `prepared`, `kept` |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

## `kept.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Source passage id |
| `document` | string | Source passage text |
| `question` | string | Parsed question |
| `answer` | string | Parsed answer (first line) |
| `quality` | float | Parsed quality score |

## `filtered.jsonl`

Fields depend on `reason`:

| Field | Type | When present | Description |
|-------|------|----------------|-------------|
| `id` | string | always | Source passage id |
| `reason` | string | always | `parse`, `length`, `faithfulness`, or `quality` |
| `question` | string | not `parse` | Parsed question |
| `answer` | string | not `parse` | Parsed answer |
| `quality` | float | `quality` | Parsed score that missed the threshold |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `docs` | int | Input passage count |
| `prepared` | int | Passages that passed the 8-word gate |
| `kept` | int | Rows written to `kept.jsonl` |
