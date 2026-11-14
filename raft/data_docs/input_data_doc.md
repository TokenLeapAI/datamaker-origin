# Input data

## `documents` (JSONL)

Stand-in for gorilla `raft.py` `txt` / `json` document loaders (PDF / API Zoo omitted).

Each line is a JSON object:

| Field | Required | Type | Notes |
|-------|----------|------|-------|
| `id` | yes | string | Unique document id |
| `text` | yes | string | Non-empty domain text to chunk |

Quick-run fixture: `io_data/input_data/documents.jsonl` (2 short passages about Berkeley and RAFT).
