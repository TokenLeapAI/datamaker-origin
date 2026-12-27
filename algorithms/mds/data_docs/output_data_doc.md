# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded.jsonl` | Stage 1 snapshot of input dialogues |
| `normalized.jsonl` | Dialogues with canonical `dialog` / `messages` |
| `embeddings.json` | Trajectory vectors and center count |
| `bins.jsonl` | `conv_id` → `bin_id` |
| `global_candidates.jsonl` | Dialogues kept by global MMR |
| `global_selected_ids.json` | Candidate ids |
| `global_bins.jsonl` | Per-bin MMR keep logs |
| `local_turns.jsonl` | Per-turn entity and form scores |
| `local_scores.jsonl` | Dialogue-level form / entity averages |
| `filter_decisions.jsonl` | Form-pass and budget keep decisions |
| `final.jsonl` | Selected dialogues plus `local_scores` |
| `unrolled.jsonl` | Assistant-turn training rows |
| `run_summary.json` | Counts, model, bins, budget, artifact index |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

If `final.jsonl` is empty, the run exits with code 1.

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `conv_id` | string | Dialogue id |
| `dialog` / `messages` | object[] | Normalized turns |
| `bin_id` | int | Global bin |
| `local_scores` | object | `n_turns`, `s_form`, `s_entity`, `s_entity_f1`, `local_score` |
| `model` / `generated_at` | string | Provenance |

Ranking uses `s_entity` after the form filter. `local_score` is stored but not used for keep decisions.

## `unrolled.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `conv_id` | string | Source dialogue |
| `context` | object[] | Turns before the assistant reply |
| `answer` | string | Assistant turn text |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `loaded` / `normalized` / `embedded` / `global_candidates` / `scored` / `final` / `unrolled` | int | Stage counts |
| `n_clusters` / `budget` | int | Bin count and final budget |
| `model` | string | Model id |
| `artifacts` | string[] | Artifact filenames listed by the runner |
