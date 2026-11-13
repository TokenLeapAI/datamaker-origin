# Output data

Each run creates a new directory under `output_dir` (default `io_data/output_data/`):

```text
io_data/output_data/run-YYYYMMDD-HHMMSS/
  run.log
  keywords.json
  …
  selected.jsonl
```

## Stage artifacts

| File | Contents |
|------|----------|
| `keywords.json` | `domain`, synonym `keywords` |
| `retrieved_passages.jsonl` | BM25-ranked passages (`rank`, `score`, `text`) |
| `pattern.txt` | Sample-pattern summary (empty if no demos) |
| `initial.jsonl` | Initial generated samples |
| `classified.jsonl` | Initial samples + `difficulty_status` |
| `adapted.jsonl` | Harder / easier rewrites |
| `scored.jsonl` | Full pool with `pass_rate` |
| `selection_summary.json` | Selection note + counts |
| `run.log` | Pipeline log |

## Final selected (`selected.jsonl`)

Minimum fields:

| Field | Type | Description |
|-------|------|-------------|
| `input` | string | Problem text |
| `output` | string | Solution / answer text |
| `source` | string | `initial` \| `harder` \| `easier` |
| `pass_rate` | float | Fraction correct over `scoring_samples` |
| `selected_rank` | int | 1…M after high-potential sort |

With `--include-extra-fields`: `model`, `generated_at`, `domain`, `passage_preview`, `vote_answer`, `difficulty_status`, `parent_input` (when present).
