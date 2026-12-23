# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `webscale_rl.jsonl` | Kept persona-conditioned QA rows |
| `rejected.jsonl` | Dropped rows (`source_doc_id`, `stage`, `reason`, …). Created only when at least one row is dropped |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

## webscale_rl.jsonl

| Field | Description |
|-------|-------------|
| `id` | `{source_doc_id}__p{persona_index}` |
| `source_doc_id` | Seed document id |
| `original_material` | Source text |
| `domain` | One of `ALL_DOMAINS` |
| `persona` | Persona used for generation |
| `question` | Generated question (with brief context) |
| `answer` | Short verifiable answer |

With `--include-extra-fields`: `model`, `generated_at`, `filter_thought`, `checker_thought`, `has_context`, `answer_correctness`, `info_leakage`.

## rejected.jsonl

Rows include `source_doc_id`, `stage`, `reason`, and stage-specific fields.
