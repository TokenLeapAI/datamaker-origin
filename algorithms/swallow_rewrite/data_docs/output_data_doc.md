# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `filtered.jsonl` | Dropped code / math rows plus `reason` |
| `sgcr.jsonl` | Successful SGCR rewrites |
| `scor.jsonl` | Successful SCOR rewrites that passed syntax and decontam |
| `math_rewritten.jsonl` | Successful math rewrites that passed decontam |
| `kept.jsonl` | Combined code + math training rows |
| `run_summary.json` | Kept / filtered counts and input caps |
| `run.log` | FILTER / LOW-SCORE / KEEP logs (and full LLM I/O if `--print-llm-io`) |

## `filtered.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Input id |
| `reason` | string | `syntax`, `sgcr_fail:…`, `scor_fail:…`, `scor_syntax`, `decontam`, `math_fail:…`, or `empty` |

## `sgcr.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Code doc id |
| `evaluation_score` | float | Parsed `### Evaluation:` score, or `-1.0` if missing |
| `improved_code` | string | Python extracted from the SGCR reply |

## `scor.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Code doc id |
| `code` | string | Python extracted from the SCOR reply |

## `math_rewritten.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Math doc id |
| `text` | string | Stripped math rewrite |

## `kept.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Source id |
| `domain` | string | `code` or `math` |
| `text` | string | SCOR code or math rewrite |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `kept` | int | Kept row count |
| `filtered` | int | Filtered row count |
| `code_in` | int | Code rows actually read (`min(file, max_code)`) |
| `math_in` | int | Math rows actually read (`min(file, max_math)`) |

The process exits `1` if `kept` is `0`.
