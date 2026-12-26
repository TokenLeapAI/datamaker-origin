# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded.jsonl` | Stage 1 snapshot of input posts |
| `ner_raw.jsonl` | Raw LLM NER spans |
| `ner_verified.jsonl` | Spans relocated against the source text |
| `ner_dropped.jsonl` | Spans dropped for type or missing-span reasons |
| `ner_reviewed.jsonl` | NER review stand-in output |
| `mcn_raw.jsonl` | Three-step English / formal / search-term fields |
| `snomed_mapped.jsonl` | SNOMED candidates and top hits |
| `final.jsonl` | Reviewed entities with SNOMED ids |
| `run_summary.json` | Counts, model, artifact index |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

If every document in `final.jsonl` has an empty entity list, the run exits with code 1.

## Entity objects

Shared span fields:

| Field | Type | Description |
|-------|------|-------------|
| `text` | string | Surface span |
| `start_offset` / `end_offset` | int | Character offsets in `text`; verification may repair LLM offsets |
| `entity_type` | string | `SYMPTOM`, `DISEASE`, `BODY_PART`, `MEDICATION`, or `PROCEDURE` |
| `confidence` | float | LLM confidence when present |
| `reasoning` | string | LLM rationale when present |

After MCN, entities may also have `english`, `formal`, and `search_term`. After SNOMED mapping they have `snomed_candidates`, `snomed_id`, `snomed_term`, and `snomed_source` (`nhs`, `snowstorm`, or `fallback`). `final.jsonl` drops `snomed_candidates` and adds `mcn_review` (`accept`, `reject`, `keep_top`, or `unmapped`) for MCN types. `BODY_PART` spans skip MCN and SNOMED.

## `ner_dropped.jsonl`

Dropped span fields plus parent `id` and `drop_reason` (`bad_type_or_empty` or `span_not_in_source`). The file is empty when every span verifies.

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` / `source` / `text` | mixed | Document identity and source post |
| `entities` | object[] | Reviewed spans |
| `model` | string | Model id |
| `generated_at` | string | UTC timestamp |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `loaded` / `final` / `entities` | int | Document and entity counts |
| `model` | string | Model id |
| `artifacts` | string[] | Artifact filenames listed by the runner |
