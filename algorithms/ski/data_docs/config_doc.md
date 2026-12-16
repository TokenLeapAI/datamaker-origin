# Config keys

All keys are required. Paths are relative to the config file directory unless absolute. Output basenames are placed under a fresh `output_dir/run-<timestamp>/` at run time.

| Key | Type | Purpose |
|-----|------|---------|
| `documents` | path | Input JSONL of raw knowledge documents |
| `output_dir` | path | Parent of per-run dirs (`run-<timestamp>/`) |
| `run_log` | filename | Basename for the run log (under run dir) |
| `prompt_generate_questions` | str | Prompt name → `prompts/generate_questions.md` |
| `prompt_generate_qa` | str | Prompt name → `prompts/generate_qa.md` |
| `ski_modes` | list[str] | Subset of `q`, `qc`, `qc-asm`, `qa`, `qa-asm`, `qca`, `qca-asm` |
| `ngrams` | list[int ≥1] | \(n\)-gram sizes to synthesize (ASM unions/joins across this list) |
| `model` | str | Provider model id (OpenAI / OpenRouter / etc.) |
| `temperature` | float | Sampling temperature for synthesis calls |
| `top_p` | float (0,1] | Nucleus sampling |
| `max_tokens` | int (≥1) | Max generation tokens |
| `reasoning` | null / bool / str / int / map | Reasoning control; OpenRouter object or OpenAI `reasoning_effort` (`none` for quick run) |
| `workers` | int (≥1) | Thread pool size over `(doc, ngram)` jobs |
| `random_seed` | int / null | Reserved for reproducibility; null allowed |
