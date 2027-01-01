# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_gold.jsonl` | Stage 1 snapshot of gold notes |
| `seeds.jsonl` | 3-word validation seeds |
| `synth_raw.jsonl` | Synthetic notes before the length filter |
| `filter_decisions.jsonl` | Token counts and keep flags |
| `synth_filtered.jsonl` | Notes that pass `min_tokens` |
| `chunks.jsonl` | Word chunks |
| `gazetteer.json` | Train-split gold entities |
| `annotated.jsonl` | Chunks plus merged entities |
| `privacy.json` | Lexical diversity, n-gram recall, entity counts |
| `final.jsonl` | Same records as `annotated.jsonl` |
| `run_summary.json` | Gold / seed / synth / final counts and privacy stats |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `{parent_id}_c{chunk_index}` |
| `parent_id` | string | Synthetic note id |
| `seed` | string | 3-word seed |
| `text` | string | Chunk text |
| `entities` | object[] | Merged spans with `label`, `text`, `start`, `end`, `source` (`gazetteer` or `llm`) |
| `annotate_raw` | string | Raw LLM annotation response |

## `privacy.json`

| Field | Type | Description |
|-------|------|-------------|
| `lexical_diversity` | float | Unique lowercase tokens / total tokens in synthetic chunks |
| `ngram_recall_3` / `ngram_recall_5` | float | Share of gold n-grams that also appear in synthetic text |
| `entity_counts` | object | Counts by entity label |
