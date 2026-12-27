# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded.jsonl` | Stage 1 snapshot of input tables |
| `services.jsonl` | Synthesized services: domain, entity keys / properties / row counts, navigations |
| `queries_raw.jsonl` | LLM queries before alignment |
| `aligned.jsonl` | Queries whose mock execution succeeded, with `execution` and `attempts` |
| `align_dropped.jsonl` | Queries that still failed after critic repair |
| `questions.jsonl` | Style candidates, centroid question, and style |
| `cot_raw.jsonl` | CoT samples and whether a gold-matching trace was kept |
| `final.jsonl` | SYNODATA-like Text-to-OData records |
| `run_summary.json` | Counts, model, artifact index |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

If `final.jsonl` is empty, the run exits with code 1.

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `synodata-{n}` using the 1-based index over generated questions, so a CoT drop would leave an id gap |
| `service_id` | string | Source service |
| `split` | string | `eval` for the last loaded service; otherwise `train` |
| `complexity` | string | Complexity tier |
| `style` | string | Centroid question style |
| `question` | string | Natural-language question |
| `query` | string | Aligned OData query |
| `cot` | string | Kept reasoning trace |
| `execution` | object[] | Gold mock-execution rows |
| `model` / `generated_at` | string | Provenance |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `loaded` / `services` / `queries_raw` / `aligned` / `questions` / `final` | int | Stage counts |
| `model` | string | Model id |
| `artifacts` | string[] | Artifact filenames listed by the runner |
