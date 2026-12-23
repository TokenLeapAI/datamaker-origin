# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `annotated.jsonl` | Every input row plus parsed `quality` and `domain` |
| `kept.jsonl` | Domain-balanced top-quality slice |
| `filtered.jsonl` | Annotated rows not selected |
| `run_summary.json` | Input and kept counts |
| `run.log` | Per-doc scores and KEEP logs (and full LLM I/O if `--print-llm-io`) |

## `annotated.jsonl` / `kept.jsonl` / `filtered.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Document id |
| `text` | string | Original document text |
| `quality` | number | Parsed quality (1–5 expected); `0` if the reply did not match |
| `domain` | string | Parsed domain, lowercased; `other` if missing |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `docs` | int | Input count |
| `kept` | int | Kept count |
