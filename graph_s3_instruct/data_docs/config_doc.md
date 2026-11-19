# Config keys

All keys are required. YAML holds values only.

| Key | Type | Purpose |
|-----|------|---------|
| `graph_data` | path | JSONL of textual triples |
| `seed_data` | path | JSONL of QA seeds |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name inside the run dir |
| `prompt_interactive_retriever` | name | Must be `interactive_retriever` |
| `t_max` | int ≥ 1 | Max MDP steps per rollout |
| `llm_rollouts_per_seed` | int ≥ 0 | GPT-style behavior-model attempts |
| `random_rollouts_per_seed` | int ≥ 0 | Random exploration attempts |
| `reward_c1` | float | Eq. 8 format-only reward |
| `reward_c2` | float | Eq. 8 partial-correctness reward |
| `model` | str | Provider model id (OpenAI / OpenRouter / etc.) |
| `temperature` | float | Behavior-model sampling temperature |
| `top_p` | float in (0, 1] | Nucleus sampling |
| `max_tokens` | int ≥ 1 | Generation cap |
| `reasoning` | null/bool/str/int/map | Reasoning control; OpenRouter object or OpenAI `reasoning_effort` |
| `workers` | int ≥ 1 | Thread pool size over seeds |
| `random_seed` | int or null | RNG seed; null → auto |

Paths are resolved relative to the config file directory.
