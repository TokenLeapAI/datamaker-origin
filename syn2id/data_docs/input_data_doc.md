# Input data

## `corpus` (JSONL)

One document per line.

| Field | Required | Type | Notes |
|-------|----------|------|-------|
| `id` | yes | string | Unique document id |
| `text` | yes | string | Full document text (chunked downstream) |
| `title` | no | string | Used in constraints metadata |
| `author` | no | string | MultiHop-RAG-style attribute |
| `source` | no | string | MultiHop-RAG-style attribute |
| `category` | no | string | MultiHop-RAG-style attribute |
| `publish_time` | no | string | MultiHop-RAG-style attribute |

Quick-run fixture: `io_data/input_data/corpus.jsonl` (5 short docs: sports/business near-duplicates + tech).
