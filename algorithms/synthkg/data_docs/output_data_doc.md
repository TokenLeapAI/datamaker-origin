# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `document_kgs.jsonl` | Per-document KG rows (config key `kg_output`) |
| `rejected.jsonl` | Decontext / ROUGE / entity / proposition / doc failures |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

## `document_kgs.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Source document id |
| `source_text` | string | Original document text |
| `entities` | list[object] | Document-level entities, deduped by lowercase `name` |
| `entities[].name` | string | Entity name |
| `entities[].type` | string | Entity type (`Entity` if the model omitted type) |
| `relations` | list[object] | Concatenated proposition triplets from all processed chunks |
| `relations[].source` | string | Head entity / argument |
| `relations[].predicate` | string | Relation |
| `relations[].target` | string | Tail entity / argument |
| `relations[].proposition` | string | Verbalized proposition |
| `chunks` | list[object] | Per-chunk processed text, entities, and relations |
| `chunks[].chunk_index` | int | 0-based chunk index |
| `chunks[].text` | string | Chunk text after optional decontextualization |
| `chunks[].entities` | list[object] | Entities extracted from that chunk |
| `chunks[].relations` | list[object] | Relations extracted from that chunk |
| `model` | string | Generator model id |
| `generated_at` | string | UTC ISO timestamp |

## `rejected.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `stage` | string | `decontext`, `rouge_filter`, `entities`, `propositions`, or `doc` |
| `doc_id` | string | Source document id |
| `chunk` | int | Chunk index when the failure is chunk-local |
| `error` | string | Present on LLM / parse / document failures |
| `rouge1` | float | Present on `rouge_filter` rows |
| `original` | string | Original chunk text on `rouge_filter` rows |
| `rewritten` | string | Rejected rewrite on `rouge_filter` rows |

A `rouge_filter` row records that the rewrite diverged; the pipeline keeps the original chunk and continues.
