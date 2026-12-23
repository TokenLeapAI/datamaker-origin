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

With `--include-extra-fields`, curated rows also copy any of these keys that are present: `model`, `generated_at`, `source_url`, `ocr_quality`, `ocr_error_token_count`, `ocr_error_rate`, `pii_replacements`, `toxicity_scores`, `rights_status`, `dedup_key`, `segments`.

`ocr_error_tokens` and `needs_ocr_correction` are used during OCR triage and stay on `intermediate_kept.jsonl`; they are not copied into `curated.jsonl`.
