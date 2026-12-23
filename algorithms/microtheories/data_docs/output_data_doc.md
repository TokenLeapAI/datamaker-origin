# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `facts_raw.jsonl` | All extracted fact lines before filtering |
| `facts_generic.jsonl` | Facts that passed the generic YES filter and soft dedup |
| `filtered.jsonl` | Dropped facts with `reason` |
| `kept.jsonl` | Top-n facts after entailment condensation |
| `run_summary.json` | End-of-run counts |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

## Fact rows (`facts_raw.jsonl`, `facts_generic.jsonl`, `kept.jsonl`)

| Field | Type | Description |
|-------|------|-------------|
| `qid` | string | Source question id |
| `fact` | string | Extracted fact text |

## `filtered.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `qid` | string | Source question id |
| `fact` | string | Dropped fact text |
| `reason` | string | `dedup` or `entailed` |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `qas` | int | Input QA count |
| `raw` | int | Raw extracted fact count |
| `generic` | int | Generic facts after soft dedup |
| `condensed` | int | Facts remaining after entailment condensation |
| `kept` | int | Facts written to `kept.jsonl` |
