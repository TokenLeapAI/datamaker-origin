# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `scores.jsonl` | Ask-LLM rows first, then Density rows (two schemas, same file) |
| `askllm_kept.jsonl` | Top-`k` docs by `askllm_score` |
| `density_kept.jsonl` | Inverse-density sample of the full pool |
| `run_summary.json` | Input count and kept-set sizes |
| `run.log` | Per-doc ASK / DENSITY logs (and full LLM I/O if `--print-llm-io`) |

## `scores.jsonl` (Ask-LLM row)

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Document id |
| `askllm_score` | float | Parsed yes/no score (`1.0`, `0.0`, `0.7`, or `0.3`; `0.0` on call failure) |
| `raw` | string | First 200 characters of the model reply or error string |

## `scores.jsonl` (Density row)

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Document id |
| `density` | float | Sum of RBF kernel values to every other document |

## `askllm_kept.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Document id |
| `text` | string | Original document text |
| `askllm_score` | float | Score used for the top-`k` cut |

`k = max(1, int(round(n * askllm_keep_ratio)))`. Ties follow the stable sort of original indices.

## `density_kept.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Document id |
| `text` | string | Original document text |
| `density` | float | Same density as the matching `scores.jsonl` Density row |

Sample size is `max(1, int(round(n * density_keep_ratio)))`, without replacement, proportional to `1 / (density + 1e-6)`, RNG seed `0`.

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `docs` | int | Input count |
| `askllm_kept` | int | Ask-LLM kept count |
| `density_kept` | int | Density kept count |

The process exits `1` if either kept set is empty.
