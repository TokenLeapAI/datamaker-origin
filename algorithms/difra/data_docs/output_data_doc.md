# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `contexts.jsonl` | Kept source contexts |
| `concepts.jsonl` | Topics, keywords, and concept strings |
| `diffused_concepts.jsonl` | Diversified, context-grounded phrases |
| `kg_raw.jsonl` | Extracted triples |
| `kg_refined.jsonl` | Refined triples |
| `qa_raw.jsonl` | Generated QA pairs before filtering |
| `filter_decisions.jsonl` | Support / consistency / keep flags |
| `final.jsonl` | Kept QA records |
| `run_summary.json` | Context count, raw QA count, final count, model, `n_qa` |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

If `final.jsonl` is empty, the run exits with code 1.

## Triple

| Field | Type | Description |
|-------|------|-------------|
| `h` / `r` / `t` | string | Head, relation, tail |

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `{context_id}-qa-{n}` using the original 1-based index in that context’s generated list. Dropped items leave id gaps rather than being renumbered |
| `context_id` / `context` | string | Source passage |
| `question` / `answer` | string | Kept QA |
| `concepts` | string[] | Diversified concepts |
| `triples` | object[] | Refined KG triples |
| `model` / `generated_at` | string | Provenance |

## `filter_decisions.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `context_id` | string | Source context |
| `question` / `answer` | string | Candidate pair |
| `supported` | bool | Token overlap / number check against the context |
| `consistent` | bool | LLM fact-check result; false if the support check already failed |
| `keep` | bool | `supported` and `consistent` |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `contexts` / `qa_raw` / `final` | int | Stage counts |
| `n_qa` | int | Requested pairs per context |
| `model` | string | Model id |
