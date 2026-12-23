# Input data

## `documents.jsonl`

One JSON object per line.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id |
| `license` | string | yes | License tag compared to `allowed_licenses` by exact equality |
| `domain` | string | yes | Domain id used for `domain_frac` / `sample_weight` |
| `text` | string | yes | Document text; whitespace-split for n-gram dedup |

Quick fixture: six short rows under `io_data/input_data/documents.jsonl` (`d1`–`d6`), including one `copyrighted` row (`d3`) and an exact duplicate of `d1` (`d5`).
