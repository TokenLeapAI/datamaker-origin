# Config

## Synthesis — `io_data/config/quick.yaml`

Every key required.

| Key | Meaning |
|-----|---------|
| `papers` / `evaluations` | input paths |
| `output_dir` | parent for `run-*` dirs |
| `examples_output` / `sharegpt_output` / `run_log` | basenames inside run dir |
| `prompt_*` | prompt template names |
| `modes` | subset of single, retrieval, comprehensive, multiple |
| `n_examples` | how many AirQA examples to synthesize |
| `explore_func` | single_text / single_table / single_formula / random |
| `explore_attempts` | retries per example |
| `max_turns` | Actor ReAct turn cap |
| `window_size` | ShareGPT sliding window |
| `retrieve_limit` | default Retrieve top-k |
| `model` | Provider model id (OpenAI / OpenRouter / etc.) |
| `temperature` / `max_tokens` | decoding |
| `reasoning` | Reasoning control; OpenRouter object or OpenAI `reasoning_effort` |
| `workers` | reserved (pipeline is serial) |
| `random_seed` | RNG seed |

## Grading — `io_data/config/eval_quick.yaml`

| Key | Meaning |
|-----|---------|
| `gold` / `pred` | gold examples + predictions JSONL |
| `output_dir` | parent for `eval-*` dirs |
| `scores_output` / `summary_output` / `run_log` | basenames inside eval dir |
| `objective_only` | skip LLM judges when true |
| `self_grade` | score `gold.answer` vs itself |
| `model` / `temperature` / `max_tokens` / `reasoning` | LLM judge settings |
