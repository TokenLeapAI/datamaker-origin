# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `scores.jsonl` | Every input row plus `align_score` (original order) |
| `kept.jsonl` | Top `keep_ratio` rows by score, emitted in original order |
| `filtered.jsonl` | Remaining scored rows |
| `run_summary.json` | Counts and `keep_ratio` |
| `run.log` | Per-row scores and KEEP / FILTER logs |

## `scores.jsonl` / `kept.jsonl` / `filtered.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Pair id |
| `image_caption` | string | Original caption field (if present) |
| `text` | string | Original text field (if present) |
| `align_score` | float | Bag-of-words cosine between caption and text |

Input fields other than `id` / `image_caption` / `text` are preserved via `{**d, "align_score": s}`.

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `docs` | int | Input count |
| `kept` | int | Kept count |
| `keep_ratio` | float | Config keep fraction |
