# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`gold` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `gold` | path | Fictional gold NER JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Chat temperature (default / smoke YAML `0.8`) |
| `max_tokens` | int | Max generation tokens (default / smoke YAML `512`) |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `samples_per_seed` | int | Synthetic notes per validation seed (default / smoke YAML `1`) |
| `min_tokens` | int | Minimum whitespace tokens to keep a synthetic note (default / smoke YAML `10`) |
| `chunk_words` | int | Chunk size in whitespace tokens (default / smoke YAML `128`) |
| `seed` | int | Loaded and passed to `random.seed`; generation does not sample with it (default / smoke YAML `42`) |

The style hint is the first gold row whose `split` is `train`. Seeds come only from `val` rows.
