# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_sentences.jsonl` | Stage 1 shuffled source rows |
| `normalized_sentences.jsonl` | Stage 2 rows plus `normalized` |
| `split.json` | BASE and EXTENSION ids |
| `sampling_trace.jsonl` | Algorithm 1 additions (`exhaustivity`, `added_id`, `entropy`, `size`) |
| `diverse.jsonl` | Patient add-only sample (BASE + selected EXTENSION) |
| `lee_sample.jsonl` / `lee_trace.jsonl` | Lee comparison sample and edits |
| `gd_sample.jsonl` / `gd_trace.jsonl` | Gradient-descent comparison sample and step losses |
| `random_control.jsonl` | BASE plus a same-size random EXTENSION slice |
| `entropy.json` | Shannon entropy for base / diverse / random / lee / gradient |
| `final.jsonl` | Exported DIVERSE corpus |
| `run_summary.json` | Sentence count, diverse/random sizes, both entropies |
| `run.log` | Stage logs |

If `final.jsonl` is empty, the run exits with code 1.

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Source sentence id |
| `text` | string | Original sentence |
| `normalized` | string | Placeholder-normalized text used for entropy |
| `split` | string | `base` or `extension` |
| `entropy` | float | Shannon entropy of the full DIVERSE set |

## `entropy.json`

| Field | Type | Description |
|-------|------|-------------|
| `base` / `diverse` / `random` / `lee` / `gradient` | float | Token-level Shannon entropy of that sample |
