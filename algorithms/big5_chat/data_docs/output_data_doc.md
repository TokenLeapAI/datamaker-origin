# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_scenarios.jsonl` | Stage 1 snapshot of scenarios |
| `prefixes.jsonl` | Base Speaker Y reply and first-five-word prefix |
| `completions.jsonl` | Trait-conditioned Speaker Y replies |
| `classified.jsonl` | Completions plus predicted level and match flag |
| `kept.jsonl` | Classifier matches, or all completions if none match |
| `dpo_pairs.jsonl` | High / low pairs per scenario and trait |
| `final.jsonl` | SFT export of kept completions |
| `run_summary.json` | Scenario, completion, keep, and pair counts |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `instruction` | string | Trait-conditioned system instruction |
| `input` | string | Speaker X utterance |
| `output` | string | Speaker Y reply |
| `trait` / `level` | string | Target trait and `high` / `low` |
| `scenario_id` | string | Source scenario |
| `predicted_level` | string | Classifier label |

## `dpo_pairs.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `scenario_id` / `trait` | string | Pair key |
| `prompt` | string | Speaker X utterance |
| `chosen_high` / `rejected_low` | string | High-trait reply vs low-trait reply |
| `chosen_low` / `rejected_high` | string | The swapped pair |
| `high_match` / `low_match` | bool | Whether each side passed the classifier |
