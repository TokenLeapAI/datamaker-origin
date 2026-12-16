# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_documents.jsonl` | Stage 1 snapshot of source docs (id, text, char/word stats, preview) |
| `loaded_replay.jsonl` | Stage 1 snapshot of replay pool |
| `strategy_raw.jsonl` | Stage 2 raw LLM responses + parse diagnostics (`heading_count`, `kept`, `ok`, …) |
| `strategies.jsonl` | Parsed learning strategies per source doc |
| `instantiate_raw.jsonl` | Stage 3 raw LLM responses + cleanup diagnostics |
| `synthetic.jsonl` | Instantiated Active Reading study documents |
| `mixture.jsonl` | Synthetic + replay mixture |
| `completion.jsonl` | Stand-in `{prompt, completion}` export |
| `run_summary.json` | End-of-run counts, mix stats, artifact index |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

## `strategies.jsonl` (minimum)

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `{source_id}__s{strategy_index}` |
| `source_id` | string | Source document id |
| `strategy_index` | int | 0-based index within the doc |
| `strategy` | string | Strategy body (markdown heading stripped) |
| `mode` | string | `agnostic` or `specific` |

## `synthetic.jsonl` (minimum)

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `{source_id}__ar{strategy_index}` |
| `source_id` | string | Source document id |
| `strategy_index` | int | Strategy index used |
| `strategy` | string | Strategy text |
| `text` | string | Instantiated synthetic document |

## `mixture.jsonl` (minimum)

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Row id |
| `text` | string | Training text |
| `source_type` | string | `active_reading` or `replay` |
