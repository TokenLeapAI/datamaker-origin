# Input data

## `documents.jsonl`

One JSON object per line.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable passage id |
| `text` | string | yes | Grounding passage (`{text}` in generate / faithfulness prompts) |

Quick fixture: three passages under `io_data/input_data/documents.jsonl`. `c1` and `c2` are short factual paragraphs; `c3` is `"Short."` and is dropped by the prepare stage (`len(text.split()) >= 8`).
