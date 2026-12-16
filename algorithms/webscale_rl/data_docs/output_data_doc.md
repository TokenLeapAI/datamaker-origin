# Output data

Each run writes `io_data/output_data/run-<timestamp>/`.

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
