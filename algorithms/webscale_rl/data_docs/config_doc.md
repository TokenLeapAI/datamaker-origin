# Config keys (`quick.yaml`)

All keys are required. Paths are relative to the config file directory unless absolute. Output basenames are placed under a fresh `output_dir/run-<timestamp>/` at run time.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Seed document JSONL |
| `fewshot_dir` | path | Directory of domain few-shot JSONL files |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `corpus_output` | filename | Kept QA JSONL name (`webscale_rl.jsonl`) |
| `rejected_output` | filename | Rejected rows JSONL name |
| `run_log` | filename | Log file name |
| `prompt_filter` | stem | Must be `filter` (`prompts/filter.md`) |
| `prompt_identifier` | stem | Must be `identifier` (`prompts/identifier.md`) |
| `prompt_generator` | stem | Must be `generator` (`prompts/generator.md`) |
| `prompt_checker` | stem | Must be `checker` (`prompts/checker.md`) |
| `prompt_fewshot_example` | stem | Must be `fewshot_example` (`prompts/fewshot_example.md`) |
| `min_tokens` | int | Keep texts with whitespace-token count **>** this value |
| `max_personas` | int | Cap personas from the identifier (≥1) |
| `num_fewshot` | int | Few-shot examples per generation call (≥1) |
| `seed` | int | RNG seed for few-shot sampling |
| `model` | string | Provider model id (OpenAI / OpenRouter / etc.) |
| `filter_temperature` | float | Material-filter chat temperature |
| `identifier_temperature` | float | Domain / persona identifier chat temperature |
| `generator_temperature` | float | QA-generator chat temperature |
| `checker_temperature` | float | Quality-checker chat temperature |
| `filter_max_tokens` | int | Material-filter max generation tokens |
| `identifier_max_tokens` | int | Identifier max generation tokens |
| `generator_max_tokens` | int | Generator max generation tokens |
| `checker_max_tokens` | int | Checker max generation tokens |
| `reasoning` | null/bool/str/int/map | Reasoning control; OpenRouter object or OpenAI `reasoning_effort` (quick: `none`) |
| `workers` | int | Parallel documents (≥1) |
