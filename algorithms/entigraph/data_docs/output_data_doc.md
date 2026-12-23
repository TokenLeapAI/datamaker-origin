# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `entities.jsonl` | Stage 2 extracted entity lists |
| `kept.jsonl` | Stage 3 synthetic relation paragraphs (one row per input doc) |
| `run_summary.json` | `docs` and `kept` counts |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

## `entities.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Source document id |
| `entities` | string[] | Up to 5 parsed entity strings |

## `kept.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Source document id |
| `entities` | string[] | Same list written to `entities.jsonl` |
| `text` | string | LLM relation paragraph (synthetic CPT text) |
| `source_doc` | string | Same as `id` |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `docs` | int | Input document count |
| `kept` | int | Rows written to `kept.jsonl` |
