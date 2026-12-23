# Config keys (`quick.yaml`)

Paths are relative to the config file directory unless absolute. Output files are written under a fresh `output_dir/run-<timestamp>/` at run time.

`documents` and `output_dir` are required. Other keys fall back to `lib/config.py` defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Source document JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log basename placed in the run dir (default `run.log`) |
| `model` | string | Provider model id for doc2query (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Chat temperature (default `0.2`) |
| `max_tokens` | int | Max generation tokens (default `128`) |
| `reasoning` | string | Loaded by config (default `none`); the chat call in `run.py` does not send it |
| `queries_per_doc` | int | Queries requested and kept per document (default `2`) |
| `long_index_min_docs` | int | Keywords with at least this many docs go to the long index (default `2`) |
| `target_chars` | int | Character budget for concatenated pack text (default `400`) |
| `packs` | int | Number of packs to emit (default `3`) |
| `seed` | int | RNG seed for keyword sampling and doc padding (default `42`) |
