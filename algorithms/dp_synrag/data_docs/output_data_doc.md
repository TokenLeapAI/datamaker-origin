# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded.jsonl` | Stage 1 snapshot of input rows |
| `documents.jsonl` | Preprocessed `{id, text}` rows |
| `keywords.jsonl` | Extracted keywords and raw LLM text |
| `histogram.json` | Noisy keyword counts |
| `clusters.jsonl` | Soft clusters: keyword, doc ids, size |
| `subsets.jsonl` | Retrieval threshold, cluster ids, kept subset ids, similarities |
| `rephrases.jsonl` | Per-document rephrases |
| `synthetic_raw.jsonl` | Aggregated synthetic texts before filtering |
| `filter_decisions.jsonl` | Self-filter responses and keep flags |
| `final.jsonl` | Kept synthetic RAG records |
| `run_summary.json` | Counts, model, artifact index |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

If `final.jsonl` is empty, the run exits with code 1.

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `synth-1`, … or `synth-fallback` |
| `cluster_keyword` | string | Cluster keyword |
| `text` | string | Aggregated synthetic note |
| `subset_ids` | string[] | Private document ids used for rephrasing |
| `filter_response` | string | Self-filter text, or `FALLBACK` |
| `model` / `generated_at` | string | Provenance |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `loaded` / `documents` / `clusters` / `subsets` / `synthetic_raw` / `final` | int | Stage counts |
| `model` | string | Model id |
| `artifacts` | string[] | Artifact filenames listed by the runner |
