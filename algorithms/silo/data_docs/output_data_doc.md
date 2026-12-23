# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `filtered.jsonl` | License rejects (`reason: license`) and near-dups (`reason: dedup`) |
| `kept.jsonl` | Licensed, de-duplicated rows plus domain weights |
| `run_summary.json` | End-of-run counts and kept-domain histogram |
| `run.log` | Stage logs |

`filtered.jsonl` is created only when at least one row is rejected. `kept.jsonl` is created only when at least one row survives; an empty keep set exits with code 1.

## `filtered.jsonl`

Input fields (`id`, `license`, `domain`, `text`) plus:

| Field | Type | Description |
|-------|------|-------------|
| `reason` | string | `license` or `dedup` |

## `kept.jsonl`

Input fields plus:

| Field | Type | Description |
|-------|------|-------------|
| `domain_frac` | float | Share of kept docs in this row’s `domain` |
| `sample_weight` | float | `upsample` if `domain_frac < rare_domain_threshold`, else `1.0` |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `docs` | int | Input document count |
| `licensed` | int | Rows that passed the license filter |
| `kept` | int | Rows written to `kept.jsonl` |
| `domains` | object | Kept-document counts keyed by `domain` |
