# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded.jsonl` | Snapshot of input documents |
| `d_ref.jsonl` | Reference split used to fit the unigram LM |
| `d_train.jsonl` | Remaining documents that are scored and pruned |
| `ref_priors.json` | `{"vocab": <unigram vocab size>}` |
| `scores.jsonl` | Per-train-doc perplexity |
| `kept.jsonl` | Train docs inside the selected band |
| `filtered.jsonl` | Train docs outside the selected band |
| `run_summary.json` | Split sizes, keep count, criterion, selection rate |
| `run.log` | Stage logs |

## `loaded.jsonl` / `d_ref.jsonl` / `d_train.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Document id |
| `text` | string | Document text |

## `scores.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Train document id |
| `ppl` | float | Unigram perplexity (`exp` of mean NLL, capped) |

## `kept.jsonl` / `filtered.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Train document id |
| `text` | string | Document text |
| `ppl` | float | Same perplexity as `scores.jsonl` |
| `decision` | string | `keep` or `filter` |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `ref` | int | Reference split size |
| `train` | int | Train split size |
| `kept` | int | Kept count |
| `criterion` | string | Band used |
| `selection_rate` | float | Config selection rate |
