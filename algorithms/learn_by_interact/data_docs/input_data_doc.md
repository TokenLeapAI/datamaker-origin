# Input data

## `documents.jsonl`

One JSON object per line. Environment documentation stand-ins.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id |
| `text` | string | yes | Documentation / tutorial text (`{text}` in prompts) |

Quick fixture: two short tool/API blurbs under `io_data/input_data/documents.jsonl` (`doc1` FileManager API, `doc2` Browser tools).
