# Config keys (`quick.yaml`)

Paths are relative to the config file directory unless absolute. All keys are required. Output names must be basenames.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Seed document JSONL |
| `validation` | path | Validation QA JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `rubrics_output` | filename | Kept rubric JSONL name (`rubrics.jsonl`) |
| `qa_output` | filename | Kept QA JSONL name (`qa_sft.jsonl`) |
| `rejected_output` | filename | Rejected / failed rows JSONL name |
| `run_log` | filename | Log file name |
| `prompt_rubrics` | string | Must be `generate_rubrics` |
| `prompt_qa` | string | Must be `generate_qa` |
| `prompt_refine` | string | Must be `refine_rubric` |
| `domain` | string | Fallback domain when a document has an empty `domain` |
| `max_docs` | int | Process only the first N documents (≥1) |
| `refine_rounds` | int | Max rubric-refine iterations (≥0) |
| `influence_refine_threshold` | float | Skip remaining refine rounds when the proxy score is ≥ this |
| `model` | string | Provider model id (OpenAI / OpenRouter / etc.) |
| `rubric_temperature` | float | Temperature for rubric generation |
| `qa_temperature` | float | Temperature for QA synthesis |
| `refine_temperature` | float | Temperature for rubric refine |
| `rubric_max_tokens` | int | Max tokens for rubric generation (≥1) |
| `qa_max_tokens` | int | Max tokens for QA synthesis (≥1) |
| `refine_max_tokens` | int | Max tokens for rubric refine (≥1) |
| `reasoning` | null/bool/str/int/map | Validated (`max`/`xhigh`/`high`/`medium`/`low`/`minimal`/`none`, or bool/int/map). Unused by this package’s chat calls |
| `workers` | int | Accepted (≥1); the pipeline processes documents serially |
