# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `cleaned.jsonl` | Pages that survived the LLM clean stage |
| `corpus.jsonl` | Pages kept after quality, MinHash, and decontam |
| `rejected.jsonl` | Clean/quality failures and filter rejects |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

This pipeline does not write `run_summary.json`.

## `cleaned.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Page id |
| `url` | string/null | Original `url` if present |
| `cleaned_text` | string | Cleaned page text |
| `notes` | string | Cleaner notes (may be empty) |

A cleaned row is written even if the page is later rejected for quality, dedup, or decontam.

## `corpus.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Page id |
| `url` | string/null | Original `url` if present |
| `text` | string | Cleaned text |
| `quality_score` | int | FineMath-style score 1–5 |
| `model` | string | Config `model` |
| `generated_at` | string | UTC ISO timestamp |

## `rejected.jsonl`

Every row includes `stage`. Remaining fields depend on that stage:

| Stage | Fields |
|-------|--------|
| `clean` | `stage`, `id`, `error` |
| `quality` | `stage`, `id`, `error` |
| `quality_filter` | `stage`, `id`, `score`, `rationale` |
| `dedup` | `stage`, `id` |
| `decontam` | `stage`, `id` |
