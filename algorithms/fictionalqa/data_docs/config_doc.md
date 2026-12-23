# Config keys (`quick.yaml`)

All keys are required. Paths are relative to the config file directory unless absolute. Output basenames are placed under a fresh `output_dir/run-<timestamp>/` at run time.

| Key | Type | Description |
|-----|------|-------------|
| `output_dir` | path | Parent of per-run dirs (`run-<timestamp>/`) |
| `inspiration_words` | path | JSON list of inspiration words |
| `seeds_output` | filename | Seeds JSONL name |
| `fictsheets_output` | filename | Fictsheets JSONL name |
| `fictions_output` | filename | Fictions JSONL name |
| `fict_qa_output` | filename | Raw fict QA JSONL name |
| `blind_grades_output` | filename | Blind attempt/grade JSONL name |
| `informed_grades_output` | filename | Informed attempt/grade JSONL name |
| `filtered_qa_output` | filename | Blind-infeasible QA JSONL name |
| `mcq_output` | filename | MCQ JSONL name |
| `completion_output` | filename | Completion-format JSONL name |
| `run_log` | filename | Log file name |
| `n_seeds` | int | Number of fictional event seeds (≥1) |
| `n_inspiration_words` | int | Words sampled per seed |
| `year_min` | int | Inclusive lower bound of the seed year range |
| `year_max` | int | Inclusive upper bound of the seed year range (`year_max` ≥ `year_min`) |
| `documents_per_style` | map | Counts per style: `news` / `social` / `encyclopedia` / `corporate` / `blog` (each ≥ 0; total ≥ 1) |
| `qa_per_fiction` | int | Short-answer QA pairs requested per fiction |
| `model` | string | Provider model id (OpenAI / OpenRouter / etc.) |
| `seed_temperature` | float | Seed-generation chat temperature |
| `fictsheet_temperature` | float | Fictsheet-expansion chat temperature |
| `fiction_temperature` | float | Fiction-writing chat temperature |
| `qa_temperature` | float | Fict-QA chat temperature |
| `attempt_temperature` | float | Blind / informed attempt chat temperature |
| `grade_temperature` | float | Answer-grade chat temperature |
| `mcq_temperature` | float | MCQ-distractor chat temperature |
| `seed_max_tokens` | int | Seed-generation max tokens |
| `fictsheet_max_tokens` | int | Fictsheet-expansion max tokens |
| `fiction_max_tokens` | int | Fiction-writing max tokens |
| `qa_max_tokens` | int | Fict-QA max tokens |
| `attempt_max_tokens` | int | Blind / informed attempt max tokens |
| `grade_max_tokens` | int | Answer-grade max tokens |
| `mcq_max_tokens` | int | MCQ-distractor max tokens |
| `reasoning` | null/bool/str/int/map | Reasoning control; OpenRouter object or OpenAI `reasoning_effort` |
| `workers` | int | Reserved concurrency knob (≥1) |
| `random_seed` | int | RNG seed for word/year sampling |
