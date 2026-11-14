# Config keys

All keys are required. Paths are relative to the config file directory unless absolute.

| Key | Type | Purpose |
|-----|------|---------|
| `documents` | path | Input JSONL of domain documents |
| `output_dir` | path | Parent of per-run dirs (`run-<timestamp>/`) |
| `triplets_output` | filename | Basename for HF-style RAFT triplets (under run dir) |
| `completion_output` | filename | Basename for completion-format JSONL (under run dir) |
| `run_log` | filename | Basename for the run log (under run dir) |
| `prompt_generate_questions` | str | Prompt name → `prompts/generate_questions.md` |
| `prompt_generate_cot_answer` | str | Prompt name → `prompts/generate_cot_answer.md` |
| `chunk_size` | int (≥1) | Whitespace-token window size per chunk |
| `questions_per_chunk` | int (≥1) | Synthetic questions to request per chunk |
| `distractors` | int (≥0) | Distractor chunks per triplet (need ≥ distractors+1 total chunks) |
| `oracle_probability` | float [0,1] | Probability \(P\) that the golden chunk is kept in context |
| `model` | str | Provider model id (OpenAI / OpenRouter / etc.) |
| `question_temperature` | float | Temperature for question generation |
| `cot_temperature` | float | Temperature for CoT answers (source uses 0) |
| `question_max_tokens` | int (≥1) | Max tokens for question generation |
| `cot_max_tokens` | int (≥1) | Max tokens for CoT answers |
| `reasoning` | null / bool / str / int / map | Reasoning control; OpenRouter object or OpenAI `reasoning_effort` (`none` for quick run) |
| `workers` | int (≥1) | Thread pool size over chunks |
| `random_seed` | int / null | RNG seed for distractors / \(P\); null → generate at run time |
