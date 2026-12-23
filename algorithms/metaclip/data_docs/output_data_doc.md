# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_pairs.jsonl` | Stage 1 snapshot of input pairs |
| `matches.jsonl` | Each pair plus `matched_entries` |
| `counts.json` | Map of metadata `entry` → number of matching pairs |
| `kept.jsonl` | Pairs that matched at least one entry and survived sampling |
| `filtered.jsonl` | Dropped pairs with `decision` |
| `run_summary.json` | End-of-run counts and artifact index |
| `run.log` | Stage logs |

## `matches.jsonl` / `kept.jsonl` (minimum)

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Pair id |
| `image_url` | string | Image locator |
| `text` | string | Caption |
| `matched_entries` | string[] | Metadata entries that substring-matched the caption |

## `filtered.jsonl` (minimum)

Same fields as `matches.jsonl`, plus:

| Field | Type | Description |
|-------|------|-------------|
| `decision` | string | `no_match` or `balanced_out` |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `pairs` | int | Input pair count |
| `kept` | int | Kept pair count |
| `t` | int | Cap used for the run |
| `artifacts` | string[] | Artifact filenames listed by the runner |
