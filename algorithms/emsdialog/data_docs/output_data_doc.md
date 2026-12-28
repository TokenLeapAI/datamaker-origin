# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_epcrs.jsonl` | Kept ePCRs plus rendered `epcr_text` |
| `extracted_concepts.jsonl` | GCS, topic-flow branch, structured / NER / merged concepts |
| `plans_raw.jsonl` | Raw planner text |
| `plans.jsonl` | Accepted or repaired plan tuples |
| `plan_checks.jsonl` | Concept and topic-flow plan checks |
| `dialogues_raw.jsonl` | Raw dialoguer text |
| `dialogues.jsonl` | Generated turns and dialogue text |
| `dialogue_checks.jsonl` | Generate-stage checks |
| `refined_raw.jsonl` | Raw refiner text |
| `style_checks.jsonl` | Refine-stage concept / topic / style checks |
| `final.jsonl` | Refined dialogues |
| `run_summary.json` | Load / final counts, model, and smoke knobs |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

If `final.jsonl` is empty, the run exits with code 1.

## Plan tuple

| Field | Type | Description |
|-------|------|-------------|
| `topic` | string | Topic-flow stage |
| `micro_intent` | string | Short intent label |
| `speaker` | string | Planned speaker, possibly empty |
| `evidence` | string[] | ePCR snippets cited by the step |

## Dialogue turn

| Field | Type | Description |
|-------|------|-------------|
| `idx` | int | 1-based turn index |
| `topic` | string | Topic-flow stage |
| `micro_intent` | string | Short intent label |
| `role` | string | Speaker role such as `Dispatcher`, `EMT`, `Patient` |
| `utterance` | string | Spoken text |

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `case_id` | string | Source ePCR id |
| `protocol` | string | Source `Protocols` label |
| `gcs` | int | GCS used for the topic-flow branch |
| `topic_flow_branch` | string | `conscious` or `coma` |
| `concepts` | string[] | Merged structured + NER concepts |
| `plan` | object[] | Plan tuples |
| `turns` | object[] | Refined dialogue turns |
| `dialogue_text` | string | Flattened transcript |
| `model` / `generated_at` | string | Provenance |
