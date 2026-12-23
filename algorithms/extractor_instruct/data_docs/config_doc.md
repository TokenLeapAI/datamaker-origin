# Config keys

## Synthesis — `io_data/config/quick.yaml`

Every key required. Paths are relative to the config file directory unless absolute. Output basenames are placed under a fresh `output_dir/run-<timestamp>/` at run time.

| Key | Type | Description |
|-----|------|-------------|
| `papers` | path | Paper corpus JSONL |
| `evaluations` | path | AirQA evaluator catalog JSON |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `examples_output` | filename | AirQA example JSONL name |
| `sharegpt_output` | filename | ShareGPT sliding-window JSONL name |
| `run_log` | filename | Log file name |
| `prompt_explorer_single` | stem | Must be `explorer_single` |
| `prompt_explorer_retrieval` | stem | Must be `explorer_retrieval` |
| `prompt_tracker_single` | stem | Must be `tracker_single` |
| `prompt_actor_react` | stem | Must be `actor_react` |
| `modes` | list[string] | Non-empty subset of `single`, `retrieval`, `comprehensive`, `multiple` |
| `n_examples` | int | How many AirQA examples to synthesize (≥1) |
| `explore_func` | string | `single_text` / `single_table` / `single_formula` / `random` |
| `explore_attempts` | int | Explorer retries per example (≥1) |
| `max_turns` | int | Actor ReAct turn cap (≥1) |
| `window_size` | int | ShareGPT sliding window in conversation messages (≥1) |
| `retrieve_limit` | int | Default Retrieve top-k (≥1) |
| `model` | string | Provider model id (OpenAI / OpenRouter / etc.) |
| `temperature` | float | Chat temperature |
| `max_tokens` | int | Max generation tokens |
| `reasoning` | null/bool/str/int/map | Reasoning control; OpenRouter object or OpenAI `reasoning_effort` |
| `workers` | int | Reserved concurrency knob (≥1); the synthesis pipeline is serial |
| `random_seed` | int/null | RNG seed; `null` draws a seed at run time |

## Grading — `io_data/config/eval_quick.yaml`

Every key required. Paths are relative to the config file directory unless absolute. Output basenames are placed under a fresh `output_dir/eval-<timestamp>/` at run time.

| Key | Type | Description |
|-----|------|-------------|
| `gold` | path | Gold AirQA examples JSONL |
| `pred` | path | Prediction JSONL |
| `output_dir` | path | Parent of `eval-<timestamp>/` |
| `scores_output` | filename | Per-uuid score JSONL name |
| `summary_output` | filename | Accuracy table filename (`evaluation.txt`) |
| `run_log` | filename | Log file name |
| `objective_only` | bool | Skip LLM judges when true |
| `self_grade` | bool | Score `gold.answer` vs itself (ignore `pred`) |
| `model` | string | LLM judge model id |
| `temperature` | float | LLM judge temperature |
| `max_tokens` | int | LLM judge max generation tokens |
| `reasoning` | string | Reasoning effort string (`none` in `eval_quick.yaml`) |

CLI `--enable-llm` overrides `objective_only: true`. CLI `--self-grade` also enables self-grade.
