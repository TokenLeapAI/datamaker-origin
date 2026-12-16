# Output data

Each run writes `io_data/output_data/run-<YYYYMMDD-HHMMSS>/`:

| File | Contents |
|------|----------|
| `curated.jsonl` | Documents that passed all curation stages |
| `rejects.jsonl` | `{id, stage, reason}` for filtered docs |
| `intermediate_kept.jsonl` | Full in-memory records after the last keep stage (debug) |
| `run.log` | Stage-level logs (and LLM I/O when `--print-llm-io`) |

## `curated.jsonl` minimum fields

`id`, `text`, `collection`, `license`, `language`

With `--include-extra-fields`, also may include: `model`, `generated_at`, `source_url`, `ocr_quality`, `pii_replacements`, `toxicity_scores`, `rights_status`, `dedup_key`, `segments`.
