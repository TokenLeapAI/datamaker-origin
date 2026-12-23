# Input data

## `documents.jsonl`

One JSON object per line.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id |
| `text` | string | yes | Source document text (`{text}` in both prompts) |

Quick fixture: two short paragraphs under `io_data/input_data/documents.jsonl` (`a1` OpenMath / Paris; `a2` QuALITY benchmark).
