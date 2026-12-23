# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`qa`, `corpus`, and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `qa` | path | QA JSONL (`id`, `question`, `answer`) |
| `corpus` | path | Retrieval corpus JSONL (`id`, `text`) |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Rationale chat temperature (default `0.2`) |
| `max_tokens` | int | Max generation tokens (default `400`) |
| `reasoning` | string | Loaded (default `none`); the local `chat()` helper does not forward it to the API |
| `top_k` | int | Number of corpus docs retrieved per question (default `2`) |
