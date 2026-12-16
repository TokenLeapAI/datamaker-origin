# Config

All keys are required. Paths are relative to the config file unless absolute.

| Key | Type | Meaning |
|-----|------|---------|
| `documents` | path | Seed JSONL |
| `fewshot_dir` | path | Directory of domain few-shot JSONL files |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `corpus_output` | basename | Kept QA JSONL name |
| `rejected_output` | basename | Rejected rows JSONL name |
| `run_log` | basename | Log file name |
| `prompt_*` | name | Must match the shipped prompt names |
| `min_tokens` | int | Keep texts with whitespace-token count **>** this value |
| `max_personas` | int | Cap personas from the identifier |
| `num_fewshot` | int | Few-shot examples per generation call |
| `seed` | int | RNG seed for few-shot sampling |
| `model` | str | OpenRouter model id |
| `*_temperature` / `*_max_tokens` | float/int | Per-stage LLM settings |
| `reasoning` | str | Passed to `llm_client` (quick: `none`) |
| `workers` | int | Parallel documents |
