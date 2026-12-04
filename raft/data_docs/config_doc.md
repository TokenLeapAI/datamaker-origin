# Config keys

All keys are required. Paths are relative to the config file directory unless absolute.

| Key | Type | Purpose |
|-----|------|---------|
| `doctype` | str | `general` (JSONL/PDF docs) or `api` (Gorilla API Zoo JSON) |
| `documents` | path | `general`: JSONL, `.pdf`, or PDF directory; `api`: JSON array file |
| `output_dir` | path | Parent of per-run dirs (`run-<timestamp>/`) |
| `triplets_output` | filename | Basename for HF-style RAFT triplets (under run dir) |
| `completion_output` | filename | Basename for completion-format JSONL (under run dir) |
| `run_log` | filename | Basename for the run log (under run dir) |
| `prompt_generate_questions` | str | `generate_questions` or `generate_api_questions` (must match `doctype`) |
| `prompt_generate_cot_answer` | str | `generate_cot_answer` or `generate_api_answer` (must match `doctype`) |
| `chunker` | str | `whitespace` or `semantic` (`general` only; ignored for `api` splitting) |
| `chunk_size` | int (≥1) | `whitespace`: token window size; `semantic`: `number_of_chunks≈ceil(len(text)/chunk_size)` (gorilla); unused for `api` |
| `embedding_model` | str | OpenAI-compatible embedding model for `chunker=semantic` (e.g. `qwen/qwen3-embedding-8b`); unused for `whitespace` / `api` |
| `questions_per_chunk` | int (≥1) | Synthetic questions to request per chunk |
| `distractors` | int (≥0) | Distractor chunks per triplet (need ≥ distractors+1 total chunks) |
| `oracle_probability` | float [0,1] | Probability \(P\) that the golden chunk is kept in context |
| `model` | str | Provider model id (OpenAI / OpenRouter / etc.) |
| `question_temperature` | float | Temperature for question generation |
| `cot_temperature` | float | Temperature for answers (source uses 0) |
| `question_max_tokens` | int (≥1) | Max tokens for question generation |
| `cot_max_tokens` | int (≥1) | Max tokens for answers |
| `reasoning` | null / bool / str / int / map | Reasoning control; OpenRouter object or OpenAI `reasoning_effort` (`none` for quick run) |
| `workers` | int (≥1) | Thread pool size over chunks |
| `random_seed` | int / null | RNG seed for distractors / \(P\); null → generate at run time |
