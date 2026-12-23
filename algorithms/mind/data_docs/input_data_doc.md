# Input data

## `documents.jsonl`

One JSON object per line.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable seed id |
| `text` | string | yes | Math passage (`{text}` in style prompts) |

Quick fixture: three short math blurbs under `io_data/input_data/documents.jsonl` (`m1` quadratic formula, `m2` Bayes, `m3` derivative).
