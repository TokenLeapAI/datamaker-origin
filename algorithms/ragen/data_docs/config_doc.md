# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`documents` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Domain document JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Chat temperature (default / smoke YAML `0.2`) |
| `max_tokens` | int | Max generation tokens (default / smoke YAML `2048`) |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `n_clusters` | int | Document-level concept clusters (default / smoke YAML `2`; paper ~15) |
| `top_chunks` | int | Chunks kept per concept stem (default / smoke YAML `2`) |
| `window` | int | Sentence window around overlapping evidence (default / smoke YAML `1`) |
| `max_single` | int | Single-stem generation cap per stem, and max stems used for single-stem QA (default / smoke YAML `2`) |
| `distractor_words` | int | Word limit filled into the distractor prompt (default / smoke YAML `80`) |
| `seed` | int | Loaded from YAML and passed to `random.seed` / K-means (default / smoke YAML `7`). The current K-means helper does not consume the seed, so clustering is deterministic given the concept strings |
