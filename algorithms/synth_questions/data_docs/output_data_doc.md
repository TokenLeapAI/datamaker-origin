# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_seeds.jsonl` | Stage 1 snapshot of seeds |
| `loaded_docs.jsonl` | Stage 1 snapshot of documents |
| `seed_dedup.jsonl` | Seeds after Jaccard / exact dedup |
| `seed_scores.jsonl` | Deduped seeds with seven-dimension scores |
| `seeds_kept.jsonl` | Seeds that pass `seed_keep_min` and the unsafe-term filter |
| `keywords.jsonl` | Kept seeds plus extracted keywords |
| `retrieved.jsonl` | Kept seeds plus retrieved `doc_id` / `document` |
| `grounded.jsonl` | Attributed grounding (`scene`, `query_compositions`) |
| `synth_raw.jsonl` | Generated instructions before scoring |
| `synth_scores.jsonl` | Synthetic instructions with scores |
| `synth_kept.jsonl` | Synthetic rows that pass `synth_keep_min` |
| `final.jsonl` | Highest-scoring kept synthetic row per topic |
| `run_summary.json` | Seed / synth / final counts and artifact index |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `synth-{doc_id}` |
| `document` | string | Source document used for generation |
| `scene` | string | Generated user / motivation scene |
| `query_compositions` | object | Ability, knowledge, extra information, and output attributes |
| `prompt` | string | Synthesized user instruction |
| `prompt_scores` | object | Seven 0/1 dimension analyses |
| `prompt_total_score` | int | Count of dimensions with `score ≥ 1` |
| `topic` | string | First extracted keyword, lowercased |
