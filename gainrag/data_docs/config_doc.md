# Config keys

All keys are required. Paths are relative to the config file directory unless absolute. Output basenames are placed under a fresh `output_dir/run-<timestamp>/` at run time.

| Key | Type | Purpose |
|-----|------|---------|
| `seed_data` | path | Input JSONL of QA + retrieved `ctxs` |
| `output_dir` | path | Parent of per-run dirs (`run-<timestamp>/`) |
| `gain_output` | filename | Basename for filtered gain-signal JSONL |
| `selector_output` | filename | Basename for selector training JSONL |
| `run_log` | filename | Basename for the run log |
| `prompt_pseudo_passage` | str | Prompt name → `prompts/pseudo_passage.md` |
| `task` | str | Instruction template key (e.g. `HotpotQA`) |
| `top_k_passages` | int (≥1) | Retrieved passages used before adding pseudo (paper 20) |
| `alpha` | float (≥0) | Contrastive weight (paper 0.5) |
| `model` | str | Provider model id (OpenAI / OpenRouter / etc.) |
| `temperature` | float | LLM temperature (quick 0.0) |
| `top_p` | float | Nucleus sampling |
| `max_tokens` | int (≥1) | Max generation tokens |
| `reasoning` | null / bool / str / int / map | Reasoning control; OpenRouter object or OpenAI `reasoning_effort` (`none` for quick run) |
| `workers` | int (≥1) | Thread pool size for per-item synthesis |
| `random_seed` | int / null | RNG seed; null → generate at run time |
