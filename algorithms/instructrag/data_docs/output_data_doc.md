# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `pairs_raw.jsonl` | Every QA row after retrieval, rationale generation, and the consistency flag |
| `kept.jsonl` | Rows whose rationale contains the gold answer (case-insensitive) |
| `filtered.jsonl` | Rows that failed the answer-substring check |
| `run_summary.json` | `qa` and `kept` counts |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

## `pairs_raw.jsonl` / `kept.jsonl` / `filtered.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | QA id |
| `question` | string | Question text |
| `answer` | string | Gold answer |
| `retrieved` | string[] | Top-k corpus ids, highest overlap first |
| `rationale` | string | LLM rationale |
| `consistent` | bool | `true` iff `answer.lower()` is a substring of `rationale.lower()` |

`kept.jsonl` rows have `consistent: true`. `filtered.jsonl` rows have `consistent: false`.

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `qa` | int | Input QA count |
| `kept` | int | Rows written to `kept.jsonl` |
