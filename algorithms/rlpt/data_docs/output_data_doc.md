# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded.jsonl` | Stage 1 snapshot of input documents |
| `dedup.jsonl` | Documents kept after near-dup filtering |
| `cleaned.jsonl` | Documents after PII masking, harmful drop, and decontam |
| `dropped_segments.jsonl` | Segment positions rejected by length / context caps |
| `prompts.jsonl` | Next-segment reasoning prompts |
| `grm.jsonl` | GRM stand-in raw response for the first prompt |
| `final.jsonl` | Same rows as `prompts.jsonl` |
| `run_summary.json` | Document and prompt counts |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

If `final.jsonl` is empty, the run exits with code 1.

## `cleaned.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Document id |
| `text` | string | Text after email / phone masking |

## `dropped_segments.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `doc` | string | Document id |
| `i` | int | Sentence index of the candidate next segment |
| `nt` | int | Next-segment token count |
| `ct` | int | Context token count |

## `prompts.jsonl` / `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `{doc_id}_{sentence_index}` |
| `doc_id` | string | Source document id |
| `context` | string | Preceding sentences joined with spaces |
| `next_segment` | string | Gold continuation sentence |
| `prompt` | string | Instruction + context asking for a `<next>` prediction |

## `grm.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | First prompt id |
| `raw` | string | GRM response; expected JSON `{"score": 0 or 1, "reason": "..."}` |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `docs` | int | Loaded document count |
| `dedup` | int | Documents kept after near-dup |
| `cleaned` | int | Documents kept after PII / harmful / decontam |
| `prompts` | int | Next-segment prompts written |
