# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_social_tags.jsonl` | Stage 1 snapshot of social tags |
| `tree.json` | Generated roots, children, and social tags |
| `tags.jsonl` | Flattened generated + social tags with depth |
| `questions.jsonl` | Synthesized instructions |
| `void.jsonl` | Questions plus initial `void_output` |
| `critiques.jsonl` | Raw critique text per question id |
| `refined.jsonl` | Void rows plus parsed critique and refined `output` |
| `final.jsonl` | Same records as `refined.jsonl` |
| `run_summary.json` | Tag, leaf, question, and final counts |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Question id (`q1`, `q2`, …) |
| `theme` / `path` | string | Source leaf |
| `task` | string | Task name |
| `difficulty` | string | `Easy`, `Medium`, or `Hard` |
| `instruction` | string | Synthesized user question |
| `void_output` | string | Initial answer |
| `critique` | string | Parsed or raw critique |
| `output` | string | Refined answer |
