# Synthesis config keys

Used by `run.py` (`io_data/config/quick.yaml`). All keys are required. Paths are relative to the config file directory unless absolute. See [config_eval_doc.md](config_eval_doc.md) for `eval_judge.py`, [config_parse_docx_doc.md](config_parse_docx_doc.md) for DOCX parse, and [config_parse_pdf_doc.md](config_parse_pdf_doc.md) for PDF parse.

| Key | Type | Purpose |
|-----|------|---------|
| `documents` | path | Input JSONL of extracted document texts |
| `output_dir` | path | Parent of per-run dirs (`run-<timestamp>/`) |
| `run_log` | filename | Basename for the run log (under run dir) |
| `prompt_ga_generation` | str | Prompt name → `prompts/ga_generation.md` |
| `prompt_generate_questions` | str | Prompt name → `prompts/generate_questions.md` |
| `prompt_generate_answer` | str | Prompt name → `prompts/generate_answer.md` |
| `prompt_generate_answer_persona` | str | Prompt name → `prompts/generate_answer_persona.md` |
| `prompt_synthesize_cot` | str | Prompt name → `prompts/synthesize_cot.md` |
| `prompt_optimize_cot` | str | Prompt name → `prompts/optimize_cot.md` |
| `synthesis_mode` | `naive` \| `persona` | QA generation path |
| `export_formats` | list[str] | Subset of `qa`, `alpaca`, `sharegpt` |
| `chunk_min_length` | int (≥1) | Merge threshold for short chunks |
| `chunk_max_length` | int (≥ min) | Split threshold for long chunks |
| `chunk_delimiters` | list[str] | Recursive split delimiters (paper Hybrid-Chunking) |
| `max_chunks` | int (≥1) | Cap chunks kept per document after hybrid chunking |
| `ga_pairs_per_doc` | int (≥1) | Genre–Audience pairs to request (persona mode) |
| `questions_per_chunk` | int (≥1) | Questions requested per (chunk[, ga]) job |
| `question_mark_dropout_prob` | float [0,1] | Probability of stripping trailing `?` / `？` |
| `cot_synthesis` | bool | When true, synthesize CoT if the answer call has no native reasoning |
| `cot_optimize` | bool | When true and a CoT exists, polish it (strip citation phrasing) |
| `model` | str | Provider model id (OpenAI / OpenRouter / etc.) |
| `temperature` | float | Sampling temperature for synthesis calls |
| `top_p` | float (0,1] | Nucleus sampling |
| `max_tokens` | int (≥1) | Max generation tokens |
| `reasoning` | null / bool / str / int / map | Reasoning control; OpenRouter object or OpenAI `reasoning_effort` (`none` for quick run) |
| `workers` | int (≥1) | Thread pool size over synthesis jobs |
| `random_seed` | int / null | Dropout + job RNG seed; null picks one at run time |
