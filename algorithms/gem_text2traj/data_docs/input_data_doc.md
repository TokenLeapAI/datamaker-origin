# Input data

## `texts.jsonl`

One JSON object per line. Unstructured passages that may or may not describe a multi-step procedure.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable text id; reused as the trajectory `id` |
| `text` | string | yes | Source paragraph or how-to |

Quick fixture: three rows under `io_data/input_data/texts.jsonl` — a takeout-order how-to, a password-reset how-to, and a descriptive tea-history paragraph with no operational steps.
