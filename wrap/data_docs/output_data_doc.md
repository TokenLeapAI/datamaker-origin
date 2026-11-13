# Output data

Each run creates a new directory under `output_dir` (default `io_data/output_data/`):

```
io_data/output_data/run-YYYYMMDD-HHMMSS/
├── synthetic.jsonl
├── mixture.jsonl
└── run.log
```

## `synthetic.jsonl`

Filtered WRAP rephrases. Written incrementally (append + flush). Resume skips existing `(source_id, style)` within the same run dir.

**Minimum schema**

| Field | Description |
|-------|-------------|
| `id` | `{source_id}__{style}` |
| `style` | `easy` / `medium` / `hard` / `qa` |
| `text` | Filtered synthetic paraphrase |
| `source_id` | Original web doc id |

**Extra** (`--include-extra-fields`): `model`, `generated_at`, `source_text` (truncated source).

## `mixture.jsonl`

Rewritten each successful mix stage. Approximates paper 1:1 real:synthetic by document count.

**Minimum schema**

| Field | Description |
|-------|-------------|
| `id` | Mixture row id |
| `text` | Document text |
| `source_type` | `real` or `synthetic` |

**Extra**: `style` (synthetic rows), `source_id`.

## `run.log`

Stage progress, counts, and (if `--print-llm-io`) full LLM prompts/responses.
