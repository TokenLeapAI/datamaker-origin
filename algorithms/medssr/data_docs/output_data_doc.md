# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_seeds.jsonl` | Stage 1 snapshot of seeds |
| `corpus.jsonl` | Stage 1 snapshot of knowledge notes |
| `rare_diseases.json` | Stage 1 snapshot of the rare-disease list |
| `seed_filter.jsonl` | Reasoning / memorization decisions |
| `reasoning_seeds.jsonl` | Seeds kept for synthesis |
| `retrieval.jsonl` | Per-item `rho`, rare flag, disease, retrieved ids, seed ids |
| `synthetic_raw.jsonl` | Parsed synthetic MCQs |
| `rollouts.jsonl` | Per-rollout choices and raw answers |
| `votes.jsonl` | Vote counts and `y_majority` |
| `dedup_decisions.jsonl` | Unique / duplicate decisions |
| `final.jsonl` | Deduplicated synthetic questions with majority labels |
| `run_summary.json` | Counts, `alpha`, `rollouts`, model, artifact index |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

If fewer than two reasoning seeds remain, or `final.jsonl` is empty, the run exits with code 1.

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `syn-1`, …. An unparsable synthesis attempt can skip an id |
| `question` | string | Synthetic stem |
| `options` | string[] | Choices labeled `A.` … `E.` when the generator emits five options |
| `y_majority` | string | Majority letter |
| `votes` | object | Letter → count |
| `rare_disease` | string or null | Injected disease when `rho < alpha` |
| `retrieved_ids` | string[] | Corpus ids used for knowledge synthesis |
| `seed_ids` | string[] | Two source seeds |
| `model` / `generated_at` | string | Provenance |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `seeds` / `reasoning_seeds` / `synthetic` / `labeled` / `final` | int | Stage counts |
| `alpha` / `rollouts` | mixed | Rare-disease rate and vote count |
| `model` | string | Model id |
| `artifacts` | string[] | Artifact filenames listed by the runner |
