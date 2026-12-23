# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `annotations.jsonl` | Per-doc scores and keep decision (no `text`) |
| `kept.jsonl` | Input `id` / `text` plus the annotation fields, `keep: true` |
| `filtered.jsonl` | Input `id` / `text` plus the annotation fields, `keep: false` |
| `run_summary.json` | Counts |
| `run.log` | Per-doc KEEP / FILTER logs |

## `annotations.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Document id |
| `category` | string | Heuristic category (`science`, `education`, `technology`, `medical`, or `other`) |
| `category_scores` | object | Hint-hit counts; `other` appears when no key category matched |
| `readability` | float | McAlpine-EFLAW score `(words + miniwords) / sentences`; `999.0` if no words |
| `tokens_per_char` | float | Whitespace token count divided by character length |
| `n_tokens` | int | Whitespace token count |
| `phi_dclm` | float | Heuristic DCLM-style quality in `[0, 1]` |
| `phi_cosmo` | float | Heuristic Cosmo-style quality in `[0, 1]` |
| `dedup_hit` | bool | `true` if a later doc shared the first-`dedup_min_tokens` fingerprint |
| `keep` | bool | Final keep decision |
| `reason` | string | `exact_substring_dedup` or `quality=… read_ok=… tpc_ok=… cat=…` |

## `kept.jsonl` / `filtered.jsonl`

Original `id` and `text` plus every `annotations.jsonl` field.

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `docs` | int | Input count |
| `kept` | int | Kept count |
| `filtered` | int | Filtered count |
| `dedup` | int | Number of docs flagged by the dedup stand-in |

The process exits `1` if `kept` is `0`.
