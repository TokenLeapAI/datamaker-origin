# Output data

Each run creates `io_data/output_data/run-<timestamp>/` with:

## `raft_triplets.jsonl`

HF-style RAFT records (one JSON object per line).

| Field | Always | Type | Notes |
|-------|--------|------|-------|
| `id` | yes | string | UUID |
| `type` | yes | string | `general` or `api call` (from `doctype`) |
| `chunk_id` | yes | int | Oracle chunk index |
| `question` | yes | string | Synthetic question |
| `context` | yes | object | `{title: [[...]], sentences: [[docs...]]}` |
| `oracle_context` | yes | string | Golden chunk text |
| `cot_answer` | yes | string | CoT label (`general`) or API-writer label (`api`) |
| `instruction` | yes | string | Shuffled docs + question (training prompt) |
| `oracle_included` | yes | bool | Whether golden chunk stayed in `context` |
| `model` | `--include-extra-fields` | string | Provider model id |
| `generated_at` | `--include-extra-fields` | string | ISO-8601 UTC |
| `source_doc_id` | `--include-extra-fields` | string | Fixture document id |

## `completion.jsonl`

OpenAI-style completion export (source `format.py`).

| Field | Type | Notes |
|-------|------|-------|
| `prompt` | string | Same as triplet `instruction` |
| `completion` | string | Same as triplet `cot_answer` |

## `run.log`

Timestamped stage log for the run (load → chunk → questions → distractors → answer → write).
