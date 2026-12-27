# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded.jsonl` | Stage 1 snapshot of input items |
| `contexts.jsonl` | Preprocessed contracts, gold labels, and retrieved snippets |
| `exploration.jsonl` | Student CoT responses and extracted answers |
| `diagnoses.jsonl` | Audit status, error types, and reproduction instructions |
| `error_bank.jsonl` | Deduplicated error instructions |
| `pairs_raw.jsonl` | Rejected / chosen pairs that passed polarity checks |
| `scores.jsonl` | Verification labels, correctness scores, and Difficulty |
| `filter_decisions.jsonl` | Keep / drop plus fallback flag |
| `final.jsonl` | Kept preference pairs |
| `run_summary.json` | Counts, `k`, `tau`, model, artifact index |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

If `final.jsonl` is empty, the run exits with code 1.

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `{source_id}-k{n}` |
| `source_id` / `task` | string | Original item |
| `contract` / `question` / `ground_truth` | string | Prompt context and gold Yes/No |
| `error_instruction` / `error_types` | mixed | Bank instruction used for the pair |
| `chosen` / `rejected` | string | Teacher traces |
| `sft_target` | string | Copy of `chosen` |
| `s_chosen` / `s_rejected` / `difficulty` | float | Verification scores; Difficulty is `s_rejected - s_chosen` |
| `model` / `generated_at` | string | Provenance |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `loaded` / `contexts` / `explorations` / `diagnoses` / `error_bank` / `pairs_raw` / `kept` | int | Stage counts |
| `k` / `tau` | mixed | Expansion and Difficulty threshold |
| `model` | string | Model id |
| `artifacts` | string[] | Artifact filenames listed by the runner |
