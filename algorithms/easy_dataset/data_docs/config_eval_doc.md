# Eval config keys

Used by `eval_judge.py` (`io_data/config/eval_quick.yaml`). All keys are required. Paths are relative to the config file directory unless absolute.

| Key | Type | Purpose |
|-----|------|---------|
| `eval_questions` | path | Input JSONL of eval items |
| `output_dir` | path | Parent of per-run dirs (`eval-<timestamp>/`) |
| `run_log` | filename | Basename for the run log (under eval dir) |
| `prompt_judge_short_answer` | str | Prompt name → `prompts/judge_short_answer.md` |
| `prompt_judge_open_ended` | str | Prompt name → `prompts/judge_open_ended.md` |
| `prompt_eval_answer` | str | Prompt name → `prompts/eval_answer.md` (answer_and_judge) |
| `eval_mode` | `judge_only` \| `answer_and_judge` | Score provided answers, or generate then score |
| `judge_model` | str | Provider model id for the teacher judge |
| `answer_model` | str | Provider model id used when generating answers |
| `judge_pass_threshold` | float [0,1] | `is_correct` cutoff (upstream default 0.6) |
| `temperature` | float | Sampling temperature for answer/judge calls |
| `top_p` | float (0,1] | Nucleus sampling |
| `max_tokens` | int (≥1) | Max generation tokens |
| `reasoning` | null / bool / str / int / map | Reasoning control; OpenRouter object or OpenAI `reasoning_effort` |
| `workers` | int (≥1) | Thread pool size over eval items |
| `random_seed` | int / null | Reserved for reproducibility; null picks one at run time |
