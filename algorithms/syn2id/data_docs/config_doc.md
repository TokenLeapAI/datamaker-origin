# Config keys

All keys are required. Paths are relative to the config file directory unless absolute. Output basenames are placed under a fresh `output_dir/run-<timestamp>/` at run time.

| Key | Type | Purpose |
|-----|------|---------|
| `corpus` | path | Input JSONL of domain documents |
| `output_dir` | path | Parent of per-run dirs (`run-<timestamp>/`) |
| `identifiers_output` | filename | Basename for keyword identifier JSONL |
| `sft_output` | filename | Basename for interleaved Stage-1 SFT JSONL |
| `preference_output` | filename | Basename for preference-pair JSONL |
| `run_log` | filename | Basename for the run log |
| `prompt_keywords` | str | Prompt name → `prompts/keywords.md` |
| `prompt_query_generation` | str | Prompt name → `prompts/query_generation.md` |
| `prompt_constraints_query` | str | Prompt name → `prompts/constraints_query.md` |
| `prompt_preference_qa` | str | Prompt name → `prompts/preference_qa.md` |
| `chunk_size` | int (≥1) | Whitespace-token window size per chunk |
| `mc` | int (≥1) | Chunk-level queries per chunk |
| `ms` | int (≥1) | Sentence-level queries per sentence |
| `mi` | int (≥1) | Constraints-based queries per document |
| `max_sentences_per_chunk` | int (≥1) | Cap on sentences used for sentence-level queries |
| `preference_queries_per_chunk` | int (≥1) | Difficult QA pairs requested per chunk |
| `top_k_negatives` | int (≥1) | Max hard negatives ranked above the positive |
| `model` | str | Provider model id (OpenAI / OpenRouter / etc.) |
| `temperature` | float | LLM temperature (paper 0.7) |
| `max_tokens` | int (≥1) | Max generation tokens |
| `reasoning` | null / bool / str / int / map | Reasoning control; OpenRouter object or OpenAI `reasoning_effort` (`none` for quick run) |
| `workers` | int (≥1) | Thread pool size for identifier generation |
| `random_seed` | int / null | Reserved RNG seed; null → generate at run time |
