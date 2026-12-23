# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded.jsonl` | Stage 1 snapshot of input docs |
| `pairs_raw.jsonl` | Every backward-constructed pair, kept or filtered |
| `kept.jsonl` | Pairs whose committee verdict starts with `y` |
| `filtered.jsonl` | Pairs whose committee verdict does not start with `y` |
| `run_summary.json` | End-of-run counts (`docs`, `kept`, `model`) |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

## Pair rows (`pairs_raw.jsonl`, `kept.jsonl`, `filtered.jsonl`)

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `p{pair_id}` (global counter across docs) |
| `doc_id` | string | Source document id |
| `seed_task` | string | Self-instruct task used to simulate the trajectory |
| `instruction` | string | Backward-constructed instruction for this sub-trajectory |
| `trajectory` | array | Sub-trajectory steps (objects from the parsed JSON `steps`, after consecutive-action dedup) |
| `committee_ok` | bool | `true` if the committee reply starts with `y` |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `docs` | int | Number of input documents |
| `kept` | int | Number of committee-kept pairs |
| `model` | string | Model id used for the run |
