# Config keys (`quick.yaml`)

Paths are relative to the config file directory unless absolute. `documents` and `output_dir` are required; other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Private labeled JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`) |
| `model` | string | Provider model id (OpenAI / OpenRouter / etc.) |
| `temperature` | float | Chat temperature |
| `max_tokens` | int | Max generation tokens |
| `reasoning` | string | Loaded from YAML; current `chat()` call does not send it to the API |
| `n_synthetic` | int | Number of LLM synthetic demos to generate |
| `subset_size` | int | Rows sampled per subset vote |
| `n_subsets` | int | Number of subset means |
| `noise_sigma` | float | Gaussian noise scale added to the mean of subset means |
| `seed` | int | RNG seed for subset sampling and noise |

The synthesis prompt is hardcoded as `prompts/synth_example.md` (not a YAML key).
