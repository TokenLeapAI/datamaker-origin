# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_target.jsonl` | Stage 1 snapshot of target rows |
| `loaded_candidates.jsonl` | Stage 1 snapshot of candidate rows |
| `embeddings.json` | Vocab size and row counts (vectors themselves are not written) |
| `scores.jsonl` | Every candidate plus distance scores |
| `kept.jsonl` | Top-`select_k` candidates |
| `filtered.jsonl` | Remaining candidates |
| `run_summary.json` | End-of-run counts and artifact index |
| `run.log` | Stage logs |

## `embeddings.json`

| Field | Type | Description |
|-------|------|-------------|
| `vocab_size` | int | Size of the bag-of-words vocab (≤ 256) |
| `n_target` | int | Number of target rows |
| `n_cand` | int | Number of candidate rows |

## `scores.jsonl` / `kept.jsonl` / `filtered.jsonl`

Input candidate fields (`id`, `text`) plus:

| Field | Type | Description |
|-------|------|-------------|
| `mean_ot_cost` | float | Mean L2 distance from the candidate BoW vector to all target vectors |
| `ot_grad_score` | float | `-mean_ot_cost` (higher is closer to the target set) |

`kept.jsonl` rows follow **input candidate order**, not rank order. Rank is recoverable by sorting on `ot_grad_score`.

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `targets` | int | Target count |
| `candidates` | int | Candidate count |
| `kept` | int | Kept count |
| `select_k` | int | Configured budget |
| `artifacts` | string[] | Artifact filenames listed by the runner |
