# Config keys (`quick.yaml`)

Paths are relative to the config file directory unless absolute. All keys are required. Output names must be basenames.

| Key | Type | Description |
|-----|------|-------------|
| `wiki_pages` | path | Wikipedia-style page JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `trees_output` | filename | Kept research-tree JSONL name (`trees.jsonl`) |
| `qa_output` | filename | Kept QA JSONL name (`qa.jsonl`) |
| `rejected_output` | filename | Rejected / failed rows JSONL name |
| `run_log` | filename | Log file name |
| `prompt_planner` | string | Must be `planner` |
| `prompt_browser` | string | Must be `browser` |
| `prompt_quality` | string | Must be `quality` |
| `max_items` | int | Max root pages to synthesize (≥1) |
| `max_iters` | int | Planner / Browser loop cap per root (≥1) |
| `min_hops` | int | Keep trees with `hop_num >= min_hops` (≥1) |
| `min_page_chars` | int | Minimum `text` length of a linked page (≥1) |
| `page_max_chars` | int | Truncate page body before prompting (≥64) |
| `root_titles` | list[string] or null | Root page titles; `null` / empty uses the first `max_items` pages |
| `model` | string | Provider model id for Planner, Browser, and quality |
| `planner_temperature` | float | Planner chat temperature |
| `browser_temperature` | float | Browser chat temperature |
| `quality_temperature` | float | Quality-judge chat temperature |
| `planner_max_tokens` | int | Planner max tokens (≥1) |
| `browser_max_tokens` | int | Browser max tokens (≥1) |
| `quality_max_tokens` | int | Quality max tokens (≥1) |
| `reasoning` | null/bool/str/int/map | Reasoning control; OpenRouter object or OpenAI `reasoning_effort` |
| `workers` | int | Accepted (≥1); the pipeline runs serially |
