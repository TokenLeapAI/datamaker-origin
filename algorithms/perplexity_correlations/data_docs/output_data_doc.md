# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded.jsonl` | Stage 1 snapshot of input pages |
| `gamma.json` | Per-domain Spearman correlations |
| `weights.json` | Capped simplex weights and domain caps |
| `kept.jsonl` | Pages kept under the token budget |
| `filtered.jsonl` | Pages dropped (ineligible domain or budget) |
| `run_summary.json` | Counts, tokens used, artifact index |
| `run.log` | Stage logs |

## `gamma.json`

| Field | Type | Description |
|-------|------|-------------|
| `domains` | list[string] | Domain order from the BPB matrix |
| `gamma` | list[float] | Spearman correlation of that domain’s BPB column with `error` |

## `weights.json`

| Field | Type | Description |
|-------|------|-------------|
| `domains` | list[string] | Same domain order |
| `weights` | list[float] | Nonnegative weights summing to 1 after the capped projection |
| `caps` | list[float] | `min(1, domain_tokens / token_budget)` |

## `kept.jsonl` / `filtered.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Page id |
| `domain` | string | Page domain |
| `text` | string | Page text |
| `n_tokens` | int | Page token count |
| `decision` | string | `keep` or `filter` |
| `domain_weight` | float | Projected weight for that domain (`0.0` if the domain is missing from the matrix) |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `docs` | int | Input page count |
| `kept` | int | Kept page count |
| `filtered` | int | Filtered page count |
| `tokens_used` | int | Sum of kept `n_tokens` |
| `token_budget` | int | Config budget |
| `artifacts` | map | `gamma`, `weights`, `kept` filenames |
