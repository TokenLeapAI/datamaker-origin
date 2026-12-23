# Config keys (`quick.yaml`)

Paths are relative to the config file directory unless absolute. All keys are required. Output names must be basenames.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Candidate document JSONL |
| `reference` | path | Reference QA JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `qa_output` | filename | Kept QA JSONL name (`qa_pairs.jsonl`) |
| `rejected_output` | filename | Rejected / failed rows JSONL name |
| `run_log` | filename | Log file name |
| `prompt_extract` | string | Must be `extract` |
| `prompt_refine` | string | Must be `refine` |
| `warmup_docs` | int | Number of leading documents used for warm-up extract (≥1) |
| `n_clusters` | int | k-means cluster count (≥1; capped at document count) |
| `docs_per_pull` | int | Documents taken from the selected cluster per MAB pull (≥1) |
| `max_pairs` | int | Stop after this many kept QA pairs (≥1) |
| `extract_ratio` | float | Fraction of documents in the MAB document budget, in (0, 1] |
| `model` | string | Provider model id (OpenAI / OpenRouter / etc.) |
| `extract_temperature` | float | Temperature for extract |
| `refine_temperature` | float | Temperature for refine |
| `extract_max_tokens` | int | Max tokens for extract (≥1) |
| `refine_max_tokens` | int | Max tokens for refine (≥1) |
| `reasoning` | null/bool/str/int/map | Reasoning control; OpenRouter object or OpenAI `reasoning_effort` |
| `workers` | int | Accepted (≥1); the pipeline runs serially |
