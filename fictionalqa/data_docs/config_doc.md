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
| `year_min` / `year_max` | int | Inclusive year range for seeds |
| `documents_per_style` | map | Counts per style: `news` / `social` / `encyclopedia` / `corporate` / `blog` |
| `qa_per_fiction` | int | Short-answer QA pairs requested per fiction |
| `model` | string | Provider model id (OpenAI / OpenRouter / etc.) |
| `seed_temperature` … `mcq_temperature` | float | Per-stage temperatures |
| `seed_max_tokens` … `mcq_max_tokens` | int | Per-stage max generation tokens |
| `reasoning` | null/bool/str/int/map | Reasoning control; OpenRouter object or OpenAI `reasoning_effort` |
| `workers` | int | Reserved concurrency knob (≥1) |
| `random_seed` | int | RNG seed for word/year sampling |
