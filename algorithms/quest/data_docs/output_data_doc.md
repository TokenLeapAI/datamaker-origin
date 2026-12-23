# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded.jsonl` | Stage 1 snapshot of source documents |
| `queries.jsonl` | Parsed queries and extracted keywords per document |
| `inverted_index.json` | Full, short, and long keyword → doc-id maps |
| `packs.jsonl` | Concatenated long-context packs |
| `kept.jsonl` | Same pack rows as `packs.jsonl` |
| `run_summary.json` | Doc / keyword / pack counts and artifact index |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

## `queries.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Source document id |
| `queries` | list[string] | Parsed query lines, at most `queries_per_doc` |
| `keywords` | list[string] | Unique keywords extracted from those queries |

## `inverted_index.json`

| Field | Type | Description |
|-------|------|-------------|
| `all` | map | Keyword → sorted list of document ids |
| `short` | map | Keywords whose doc list is shorter than `long_index_min_docs` |
| `long` | map | Keywords whose doc list has at least `long_index_min_docs` docs |

## `packs.jsonl` / `kept.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `pack_id` | string | `p1`, `p2`, … |
| `keyword` | string | Sampled keyword that seeded the pack |
| `doc_ids` | list[string] | Documents concatenated into the pack |
| `text` | string | Document texts joined with blank lines |
| `n_chars` | int | `len(text)` |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `docs` | int | Input document count |
| `keywords` | int | Inverted-index key count |
| `packs` | int | Pack count |
| `target_chars` | int | Config character budget |
| `model` | string | Query model id |
| `artifacts` | map | `queries`, `inverted_index`, `packs`, `kept` filenames |
