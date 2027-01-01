# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`clusters` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `clusters` | path | Related-article cluster JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Chat temperature (default / smoke YAML `0.7`) |
| `max_tokens` | int | Max generation tokens (loader default `768`; smoke YAML `1536`) |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `keep_top` | int | Highest-scoring parsed rows kept (default / smoke YAML `3`) |
| `seed` | int | RNG seed for style-template sampling (default / smoke YAML `42`) |
| `templates` | list | Template ids from `A`–`N` plus `style` (loader default `A`, `E`, `G`, `style`; smoke YAML `A`, `B`, `E`, `G`, `style`) |

Unknown template names raise `ValueError`. The runner currently emits one snippet pair per cluster. `keep_top` keeps the globally highest-scoring rows, not a per-cluster quota. Snippet pairing is hardcoded: sentences longer than 10 words, cross-document cosine `< 0.7`, context radius 3.
