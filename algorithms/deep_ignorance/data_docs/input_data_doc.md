# Input data

## `documents.jsonl`

One JSON object per line. Both fields are required strings.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id |
| `text` | string | yes | Document text scanned for blocklist keywords |

Quick fixture: six short paragraphs under `io_data/input_data/documents.jsonl` (clean history / math, one keyword, and three two-keyword cases).

## `blocklist.csv`

CSV with a header row.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `keyword` | string | yes | Term matched as a case-insensitive substring of document text |
| `pos_ratio` | float | yes | Compared with `pos_ratio_threshold`; non-numeric values are treated as `0` |
| `is_relevant` | string/bool | no | Kept when lowercased value is `1` / `true` / `yes` / `y` (default `True` if omitted) |

A row is used only if `keyword` is non-empty, `pos_ratio > pos_ratio_threshold`, and `is_relevant` is true. An empty list after filtering is an error.

Quick fixture: five rows under `io_data/input_data/blocklist.csv` (`proxy_*` terms plus one low `pos_ratio` benign word).
