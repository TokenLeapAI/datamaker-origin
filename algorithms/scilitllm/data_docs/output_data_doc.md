# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `scored.jsonl` | Every input doc after cleanup and quality scoring |
| `cpt_kept.jsonl` | CPT survivors after `keep_ratio` / `min_score` |
| `kept.jsonl` | Instruction pairs that survived Levenshtein dedup |
| `filtered.jsonl` | Instruction pairs dropped as near-duplicates |
| `run_summary.json` | Doc, CPT-keep, and instruction counts |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

## `scored.jsonl` / `cpt_kept.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Document id |
| `text` | string | Original excerpt |
| `cleaned` | string | LLM cleanup output |
| `score` | float | Parsed quality score (`0` if `SCORE:` is missing) |

## `kept.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `doc_id` | string | Source document id |
| `task` | string | Task type used for that document |
| `instruction` | string | Synthesized instruction |
| `output` | string | Synthesized output |

## `filtered.jsonl`

Same fields as `kept.jsonl`, plus:

| Field | Type | Description |
|-------|------|-------------|
| `decision` | string | Always `dedup` |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `docs` | int | Input document count |
| `cpt_kept` | int | CPT keep count |
| `instructions` | int | Deduped instruction count |
