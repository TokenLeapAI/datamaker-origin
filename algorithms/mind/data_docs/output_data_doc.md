# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded.jsonl` | Stage 1 snapshot of seed docs |
| `dialogues_raw.jsonl` | Every generated dialogue (kept or filtered) |
| `kept.jsonl` | Dialogues with `n_words >= min_words` |
| `filtered.jsonl` | Dialogues below `min_words` |
| `blend_listing.jsonl` | Id listing of kept synthetics plus raw seeds |
| `run_summary.json` | End-of-run counts and artifact index |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

## Dialogue rows (`dialogues_raw.jsonl`, `kept.jsonl`, `filtered.jsonl`)

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `{seed_id}_{style}` |
| `seed_id` | string | Source document id |
| `style` | string | Prompt stem used |
| `text` | string | Generated dialogue |
| `n_words` | int | `len(text.split())` |

## `blend_listing.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `type` | string | `synthetic` or `raw` |
| `id` | string | Kept dialogue id or raw seed id |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `seeds` | int | Input seed count |
| `raw` | int | Generated dialogue count |
| `kept` | int | Kept dialogue count |
| `filtered` | int | Filtered dialogue count |
| `model` | string | Model id used for the run |
| `artifacts` | object | Map of artifact roles to filenames (`dialogues_raw`, `kept`, `blend`) |
