# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`docs` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `docs` | path | Grounded document JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Chat temperature (default / smoke YAML `0.4`) |
| `max_tokens` | int | Max generation tokens (default / smoke YAML `1024`) |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `conversation_length` | int | Links / turns per conversation (default / smoke YAML `3`) |
| `num_conversations` | int | Conversations to sample (default / smoke YAML `2`) |
| `min_context_chars` | int | Minimum context length to keep a document (default / smoke YAML `80`) |
| `max_answer_words` | int | Curation cap on answer words (default / smoke YAML `80`) |
| `seed` | int | RNG seed for chain sampling and style choice (default / smoke YAML `42`) |
