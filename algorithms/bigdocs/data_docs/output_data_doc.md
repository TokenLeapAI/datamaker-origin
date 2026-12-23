# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `kept.jsonl` | Rows that passed the license + non-empty text filter, rewritten to `bigdocs_v1` |
| `filtered.jsonl` | Rejected input rows plus `reason` |
| `run_summary.json` | Counts and sorted allow-list |
| `run.log` | Per-row KEEP / FILTER logs |

## `kept.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Document id |
| `license` | string/null | Original license field |
| `modality` | string/null | Original modality field |
| `text` | string | Stripped document text |
| `image_ref` | string/null | Original image reference |
| `schema` | string | Always `bigdocs_v1` |

## `filtered.jsonl`

Original input fields plus:

| Field | Type | Description |
|-------|------|-------------|
| `reason` | string | Always `license_or_empty` |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `docs` | int | Input count |
| `kept` | int | Kept count |
| `allowed` | list[string] | Sorted lowercased allow-list |
