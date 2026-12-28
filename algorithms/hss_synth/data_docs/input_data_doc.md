# Input data

## `docs.jsonl`

One JSON object per line. Web-style source documents.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `doc_id` | string | yes | Stable document id |
| `source` | string | yes | Source tag. `books`, `arxiv`, and `wikipedia` are kept; `c4` / `commoncrawl` may be subsampled; `github` and `stackexchange` are dropped; other tags are dropped as unknown |
| `text` | string | yes | Document text. Leading crawl chrome lines are stripped before heuristic filters |

Quick fixture: five documents under `io_data/input_data/docs.jsonl` — a Wikipedia history essay with crawl header lines, a books psychology essay, a GitHub code dump, a near-duplicate Wikipedia page, and a 3-token Common Crawl stub.
