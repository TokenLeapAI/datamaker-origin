# Config keys

All keys are required. Paths are relative to the config file directory unless absolute. Prompt values are template **names** mapped to `prompts/<name>.md`.

| Key | Type | Purpose |
|-----|------|---------|
| `seed_data` | path | Source domain documents JSONL |
| `replay_data` | path | FineWeb replay JSONL fixture (e.g. `fineweb10.jsonl`) |
| `qa_pairs_output` | path | Intermediate QA pairs |
| `qa_responses_output` | path | Intermediate explained responses |
| `strategies_output` | path | Intermediate AR strategies |
| `focal_docs_output` | path | Intermediate Focal Rewriting AR docs |
| `output` | path | Final mixed training JSONL |
| `run_log` | path | Base path for timestamped run logs |
| `prompt_qa_pair_generation` | str | Table 6 prompt name |
| `prompt_qa_response` | str | Explained-response prompt name |
| `prompt_ar_strategies` | str | Table 10 prompt name |
| `prompt_focal_rewrite_ar` | str | Table 12 prompt name |
| `qa_pairs_per_doc` | int | Max QA pairs kept per source doc |
| `strategies_per_doc` | int | Max AR strategies kept per source doc |
| `focal_docs_per_source` | int | Focal rewrites per source doc |
| `replay_ratio` | float | Target replay fraction in the mix (`0.1` in paper) |
| `pack_sequences` | bool | If true, pack mixed texts with EOD delimiter |
| `sequence_length_chars` | int | Char-length stand-in for paper 2048-token packing |
| `eod_delimiter` | str | Delimiter between packed instances |
| `model` | str | Provider model id (OpenAI / OpenRouter / etc.) |
| `qa_temperature` | float | QA generation temperature (paper `1.0`) |
| `qa_top_p` | float | QA top-p (paper `1.0`) |
| `qa_max_tokens` | int | QA max tokens |
| `doc_temperature` | float | Document/strategy temperature (paper `0.7`) |
| `doc_top_p` | float | Document top-p (paper `0.95`) |
| `doc_max_tokens` | int | Document/strategy max tokens |
| `reasoning` | null/bool/str/int/map | Reasoning control; OpenRouter object or OpenAI `reasoning_effort` |
| `workers` | int | Thread pool size for LLM stages |
| `random_seed` | int/null | Shuffle / sample seed |
