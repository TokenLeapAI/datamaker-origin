# Config keys (`quick.yaml`)

Keys present in `io_data/config/quick.yaml`. Paths resolve relative to the config file unless absolute. `documents` and `output_dir` are required by `load_config`; the remaining keys have code defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Document JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (written inside the run dir) |
| `model` | string | Provider model id for the LLM re-ranker |
| `temperature` | float | Chat temperature |
| `max_tokens` | int | Max tokens for the re-rank reply |
| `reasoning` | string | Loaded from YAML; `common_lib.llm.chat` does not send it to the API |
| `bi_threshold` | float | Minimum bag-of-words cosine to propose a candidate pair |
| `rerank_threshold` | float | Minimum LLM (or fallback) score to union a pair |
