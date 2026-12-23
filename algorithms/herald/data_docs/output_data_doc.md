# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `ordered.jsonl` | Input rows after dependency-order sort |
| `pairs_raw.jsonl` | Every informalize + augment + NLI attempt |
| `kept.jsonl` | Informal pairs kept for training (paraphrase or original-only) |
| `filtered_aug.jsonl` | Attempts whose paraphrase failed NLI |
| `run_summary.json` | `docs`, `kept`, `model` |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

## `pairs_raw.jsonl` / NLI-pass rows in `kept.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Statement id |
| `formal` | string | Formal statement |
| `informal` | string | LLM informalization |
| `augmented` | string | LLM paraphrase |
| `nli_ok` | bool | Whether the NLI reply started with `y` |
| `nli_raw` | string | Raw NLI reply |

## NLI-fail rows in `kept.jsonl`

Same fields as above, except:

| Field | Type | Description |
|-------|------|-------------|
| `augmented` | null | Paraphrase dropped |
| `nli_ok` | bool | `false` |
| `decision` | string | `keep_original_only` |

## `filtered_aug.jsonl`

Same schema as `pairs_raw.jsonl` for NLI-fail attempts.

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `docs` | int | Statement count after ordering |
| `kept` | int | Rows written to `kept.jsonl` (equals `docs` when every statement is processed) |
| `model` | string | Model id from config |
