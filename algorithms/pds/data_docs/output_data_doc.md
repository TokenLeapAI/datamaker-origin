# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_docs.jsonl` | Stage 1 snapshot of corpus docs |
| `downstream.jsonl` | Stage 1 snapshot of downstream guides |
| `proxy.jsonl` | Uniform proxy sample |
| `proxy_scores.jsonl` | LLM proxy scores (PMP stand-in) |
| `scorer.json` | Fitted BoW vocab and ridge weights |
| `scores.jsonl` | Inferred scores for every corpus doc |
| `kept.jsonl` | Gumbel-Top-K keeps |
| `filtered.jsonl` | Remaining scored docs |
| `run_summary.json` | Counts, knobs, artifact index |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

## `proxy.jsonl` / `loaded_docs.jsonl` / `downstream.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Row id |
| `text` | string | Text |

## `proxy_scores.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Proxy doc id |
| `text` | string | Proxy doc text |
| `gamma_proxy` | float \| null | Parsed score (`SCORE:` line, else first number in 0–100) |
| `raw` | string | LLM reply truncated to 300 characters |

## `scorer.json`

| Field | Type | Description |
|-------|------|-------------|
| `vocab` | list | Up to 200 most common proxy tokens |
| `weights` | list | Ridge weights, last entry is the bias |

## `scores.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Corpus doc id |
| `text` | string | Corpus doc text |
| `score` | float | Ridge prediction |

## `kept.jsonl` / `filtered.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Corpus doc id |
| `text` | string | Corpus doc text |
| `score` | float | Inferred score |
| `decision` | string | `keep` or `filter` |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `docs` | int | Corpus size |
| `proxy` | int | Proxy sample size |
| `kept` | int | Kept count |
| `filtered` | int | Filtered count |
| `selection_ratio` | float | Config value |
| `gumbel_tau` | float | Config value |
| `model` | string | Proxy-score model id |
| `artifacts` | map | `proxy_scores`, `scores`, `kept`, `filtered` filenames |
