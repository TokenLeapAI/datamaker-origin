# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_schemas.jsonl` | Stage 1 snapshot of kept schemas |
| `sampled_controls.jsonl` | Sampled format, complexity, question type, and temperature |
| `generated_raw.jsonl` | Parsed tuples or parse failures |
| `syntax_kept.jsonl` / `syntax_dropped.jsonl` | Regex Cypher syntax filter |
| `aligned_kept.jsonl` / `aligned_dropped.jsonl` | Ontology identifier alignment |
| `likelihood_scores.jsonl` | Full vs ablated context token-F1 scores |
| `final.jsonl` | Kept instruction tuples |
| `run_summary.json` | Counts, model, artifact index |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

The runner returns 0 even if `final.jsonl` is empty.

## `sampled_controls.jsonl`

Schema fields plus:

| Field | Type | Description |
|-------|------|-------------|
| `ontology_format` | string | Sampled ontology serialization |
| `query_complexity_level` | string | Sampled complexity description |
| `question_type` | string | Sampled question-style description |
| `temperature` | float | Synthesis temperature |

## `generated_raw.jsonl`

Control fields plus `raw`, `parse_ok`, and, on success, `ontology`, `query`, `question`, `reasoning`, `instruction`.

## `syntax_*` / `aligned_*`

Generated fields plus `syntax_ok` / `syntax_reason` or `align_ok` / `align_reason`.

## `likelihood_scores.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Schema / tuple id |
| `gold_query` | string | Synthesized query |
| `pred_*` / `score_*` | string / float | Regenerated query and token F1 for `full`, `drop_o`, `drop_q`, `drop_r` |
| `reduced_min` | float | Minimum ablation F1 |
| `keep` | bool | `score_full ≥ reduced_min` |

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Tuple id |
| `instruction` | string | Shared Text-to-Cypher instruction |
| `ontology` / `question` / `reasoning` / `query` | string | Synthesized fields |
| `ontology_format` / `query_complexity_level` / `question_type` / `temperature` | mixed | Sampled controls |
| `likelihood_full` | float | Full-context token F1 |
| `model` | string | Generator model id |
| `generated_at` | string | UTC timestamp |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `n_schemas` / `n_parsed` / `n_syntax_kept` / `n_aligned_kept` / `n_final` | int | Stage counts |
| `model` | string | Model id |
| `artifacts` | string[] | Artifact filenames listed by the runner |
