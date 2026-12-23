# Input data

## `documents.jsonl`

One JSON object per line.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id |
| `text` | string | yes | Scientific excerpt to clean, score, and ground instructions |

Quick fixture: three short excerpts under `io_data/input_data/documents.jsonl` (graphene, CRISPR-Cas9, and a junk non-science string).

## `tasks.jsonl`

One JSON object per line.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Task row id (loaded; synthesis uses `task`) |
| `task` | string | yes | Task type filled into `prompts/instruct.md` |

Quick fixture: two tasks under `io_data/input_data/tasks.jsonl` (`entity_extraction`, `summarization`).
