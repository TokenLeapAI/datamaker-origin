# Config keys

All keys are required. Paths are relative to the config file directory unless absolute. Output basenames are placed under a fresh `output_dir/run-<timestamp>/` at run time.

| Key | Type | Purpose |
| --- | --- | --- |
| `candidates` | path | Candidate citation pairs JSONL |
| `expert_refs` | path | Expert paper–brief refs JSONL (uses first 3) |
| `output_dir` | path | Parent of per-run dirs (`run-<timestamp>/`) |
| `corpus_output` | filename | Basename for corpus JSONL |
| `completion_output` | filename | Basename for completion-format JSONL |
| `run_log` | filename | Basename for the run log |
| `prompt_coarse_filter` | str | Prompt name → `prompts/coarse_filter.md` |
| `prompt_fine_filter` | str | Prompt name → `prompts/fine_filter.md` |
| `prompt_in_context_polish` | str | Prompt name → `prompts/in_context_polish.md` |
| `max_citations` | int (≥0) | Keep policies citing ≤ this many papers |
| `max_policy_pages` | int (≥1) | Prefer briefs under this page count |
| `max_doc_similarity` | int (0–5) | Fine-filter stand-in cutoff (pass if ≤) |
| `model` | str | Provider model id (OpenAI / OpenRouter / etc.) |
| `filter_temperature` | float | Coarse/fine judge temperature |
| `polish_temperature` | float | Polish temperature |
| `filter_max_tokens` | int (≥1) | Judge max tokens |
| `polish_max_tokens` | int (≥1) | Polish max tokens |
| `reasoning` | null / bool / str / int / map | Reasoning control; OpenRouter object or OpenAI `reasoning_effort` (`none` for quick run) |
| `workers` | int (≥1) | Thread pool size |
| `random_seed` | int / null | Loaded and stored on the config object; the quick-run loop does not currently sample with it |
