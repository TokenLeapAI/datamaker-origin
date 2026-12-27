# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_tables.json` | Table keys and lexicon categories |
| `personas.jsonl` | Sampled demographics and risk factors |
| `visits.jsonl` | Year, window, stage, and visit type |
| `keyword_plans.jsonl` | Visit rows plus sampled keywords |
| `notes.jsonl` | Generated SOAP notes |
| `annotations.jsonl` | All annotated sentences, including `none` |
| `final.jsonl` | Kept symptom-labeled sentences |
| `run_summary.json` | Patient / visit / note / final counts, model, density |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

If `final.jsonl` is empty, the run exits with code 1.

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `{note_id}-{n}`, with `n` counted globally across notes rather than restarting per note |
| `patient_id` / `note_id` | string | Source patient and note |
| `sentence` | string | Annotated sentence |
| `label` | string | One of the five symptom categories |
| `year_to_dx` | int | Visit year relative to diagnosis |
| `visit_type` | string | Sampled visit type |
| `model` / `generated_at` | string | Provenance |

Sentences labeled `none`, or whose text starts with care-plan verbs, stay in `annotations.jsonl` only.

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `patients` / `visits` / `notes` / `final` | int | Stage counts |
| `density` | float | Keyword density used for the run |
| `model` | string | Model id |
