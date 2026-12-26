# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_instructions.jsonl` / `loaded_bench.jsonl` | Stage 1 snapshots |
| `dedup_pairs.jsonl` | High-similarity instruction pairs |
| `dedup_kept.jsonl` / `dedup_dropped.jsonl` | Dedup survivors and drops, with `dup_connections` |
| `difficulty_scores.jsonl` / `difficulty_kept.jsonl` | Difficulty scores and the keep window |
| `classified.jsonl` | Taxonomy labels |
| `decontam_kept.jsonl` / `decontam_dropped.jsonl` | Bench-isolation filter |
| `responses.jsonl` | Candidate answers |
| `rubrics_raw.jsonl` / `rubrics_audited.jsonl` | Rubric synthesis and HITL stand-in |
| `labels.jsonl` | Per-response S1/S2/S3 scores |
| `final.jsonl` | Preference records |
| `run_summary.json` | Counts, model, artifact index |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

The runner returns 0 even if `final.jsonl` is empty.

## `difficulty_scores.jsonl`

Instruction fields plus `difficulty`, `difficulty_reason`, and `dup_connections`.

## `classified.jsonl`

Difficulty fields plus `category`, `major_category`, and `category_reason`.

## `responses.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Instruction id |
| `response_id` | string | `{id}_r{k}` |
| `instruction` | string | Source instruction |
| `response` | string | Generated answer |

## `labels.jsonl`

Response fields plus `eval`, `eval_raw`, and `scores` (`S1`, `S2`, `S3`).

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` / `instruction` / `source` | mixed | Instruction identity |
| `category` / `major_category` / `difficulty` | mixed | Curation labels |
| `rubric` | object | Audited `main` / `excellence` / `safety` criteria |
| `chosen` / `rejected` | string | Preference pair |
| `chosen_scores` / `rejected_scores` | object | `S1`, `S2`, `S3` |
| `model` | string | Generator model id |
| `generated_at` | string | UTC timestamp |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `n_loaded` / `n_dedup_kept` / `n_difficulty_kept` / `n_classified` / `n_decontam_kept` / `n_responses` / `n_final` | int | Stage counts |
| `model` | string | Model id |
| `artifacts` | string[] | Artifact filenames listed by the runner |
