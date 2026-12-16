# Config keys

All keys are required. Paths are relative to the config file directory unless absolute. Output basenames are placed under a fresh `output_dir/run-<timestamp>/` at run time.

| Key | Type | Purpose |
|-----|------|---------|
| `web_docs` | path | Input JSONL of raw webpages |
| `output_dir` | path | Parent of per-run dirs (`run-<timestamp>/`) |
| `it_output` | filename | Basename for IT-pair JSONL |
| `run_log` | filename | Basename for the run log |
| `prompt_author` | str | Prompt name → `prompts/author.md` |
| `prompt_wi_all` | str | Prompt name → `prompts/wi_all.md` |
| `prompt_wi_part` | str | Prompt name → `prompts/wi_part.md` |
| `prompt_wr_all` | str | Prompt name → `prompts/wr_all.md` |
| `prompt_wr_part` | str | Prompt name → `prompts/wr_part.md` |
| `prompt_wi_response` | str | Prompt name → `prompts/wi_response.md` |
| `prompt_wr_refine` | str | Prompt name → `prompts/wr_refine.md` |
| `section_method` | str | `uniform` or `gaussian` |
| `minhash_threshold` | float (0,1] | Jaccard threshold for request dedup (paper 0.7) |
| `minhash_num_perm` | int (≥1) | MinHash signature size (paper 128) |
| `save_num` | int (≥1) | Max pairs after WI:WR merge (paper 100000) |
| `model` | str | Provider model id (OpenAI / OpenRouter / etc.) |
| `temperature` | float | LLM temperature (paper GPT-4o-mini 0.7) |
| `top_p` | float | Nucleus sampling (paper GPT-4o-mini 1.0) |
| `max_tokens` | int (≥1) | Max generation tokens |
| `reasoning` | null / bool / str / int / map | Reasoning control; OpenRouter object or OpenAI `reasoning_effort` (`none` for quick run) |
| `workers` | int (≥1) | Thread pool size for per-doc synthesis |
| `random_seed` | int / null | RNG seed; null → generate at run time |
