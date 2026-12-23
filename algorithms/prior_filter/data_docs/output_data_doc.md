# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `doc_scores.jsonl` | Per-doc token count, `μ`, `σ`, and `too_short` |
| `kept.jsonl` | Docs inside the median-band intersection |
| `filtered.jsonl` | Docs outside the band or below `min_tokens` |
| `token_priors.json` | Prior mode, vocab size, and top-50 token priors |
| `run_summary.json` | Counts, medians, and artifact index |
| `run.log` | Per-doc scores and KEEP / FILTER logs |

## `doc_scores.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `doc_id` | string | Document id |
| `n_tokens` | int | Token count under the configured tokenizer |
| `mu` | float | Mean `log p_prior` (`NaN` if empty) |
| `sigma` | float | Sample std of `p_prior * 1000` (`NaN` if empty) |
| `too_short` | bool | `n_tokens < min_tokens` |

## `kept.jsonl` / `filtered.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Document id |
| `text` | string | Original text |
| `mu` | float | Prior mean |
| `sigma` | float | Prior std |
| `n_tokens` | int | Token count |
| `delta_mu` | float/null | `|μ − median_μ|`; `null` if shorter than `min_tokens` |
| `delta_sigma` | float/null | `|σ − median_σ|`; `null` if shorter than `min_tokens` |
| `decision` | string | `keep` or `filter` |

## `token_priors.json`

| Field | Type | Description |
|-------|------|-------------|
| `mode` | string | `tf` or `tfdf` |
| `vocab_size` | int | Number of prior keys |
| `top` | list | Up to 50 `[token, prior]` pairs, highest prior first |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `docs` | int | Input count |
| `kept` | int | Kept count |
| `filtered` | int | Filtered count |
| `retain_ratio_target` | float | Config `retain_ratio` |
| `prior_mode` | string | Config prior mode |
| `tokenizer` | string | Config tokenizer |
| `median_mu` | float | Median `μ` over eligible docs |
| `median_sigma` | float | Median `σ` over eligible docs |
| `artifacts` | object | Basenames for scores, kept, filtered, and `token_priors.json` |

The process exits `1` if `kept` is `0`.
