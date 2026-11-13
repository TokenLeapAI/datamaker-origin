# Input data

## `web_docs` (JSONL)

Raw web documents to rephrase (paper: C4). Quick-run fixture: `io_data/input_data/web_docs.jsonl` (3 short docs inspired by Appendix H C4 examples).

| Field | Required | Description |
|-------|----------|-------------|
| `id` | yes | Unique document id |
| `text` | yes | Document body |
| `url` | no | Optional source URL (passthrough only; unused by pipeline) |
