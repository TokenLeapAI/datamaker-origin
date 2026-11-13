# Config keys

Every key in `REQUIRED_KEYS` must be present. Paths are relative to the config file unless absolute.

| Key | Type | Quick-run value | Notes |
|-----|------|-----------------|-------|
| `task_definition` | path | `../input_data/task_definition.json` | Or `../input_data/task_definitions/<task>.json` |
| `demo_examples` | path \| null | `../input_data/demo_examples.jsonl` | null skips demos |
| `passages_dir` | path | `../input_data/passages` | directory of `*.jsonl` |
| `output_dir` | path | `../output_data` | parent of per-run dirs (`run-<timestamp>/`) |
| `output` | filename | `selected.jsonl` | final selection (inside the run dir) |
| `run_log` | filename | `run.log` | pipeline log (inside the run dir) |
| `prompt_*` | string | template names under `prompts/` | |
| `num_initial` | int | 2 | paper 500 |
| `num_selected` | int | 2 | paper 500 |
| `scoring_samples` | int | 2 | paper 64 |
| `majority_votes` | int | 2 | paper 16 |
| `passage_top_k` | int | 3 | paper ~10000 |
| `instructor_model` | string | `qwen/qwen3.5-flash-02-23` | generation / rewrite |
| `base_model` | string | same as instructor | classify + score stand-in |
| `instructor_temperature` | float | 0.7 | |
| `base_classify_temperature` | float | 0.0 | |
| `base_score_temperature` | float | 0.7 | |
| `max_tokens` | int | 1024 | |
| `top_p` | float | 0.9 | |
| `reasoning` | bool/str/int/object/null | `none` | Reasoning control; OpenRouter object or OpenAI `reasoning_effort` |
| `workers` | int | 1 | reserved; pipeline is sequential |
| `random_seed` | int \| null | 42 | null → random at runtime |
