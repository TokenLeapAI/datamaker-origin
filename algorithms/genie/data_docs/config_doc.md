# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`documents` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Passage JSONL (`id`, `text`) |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | QA-generation temperature (default `0.0`). Faithfulness and quality calls are hardcoded to `0.0`. |
| `max_tokens` | int | QA-generation max tokens (default `256`). Judge calls are hardcoded to `8`. |
| `reasoning` | string | Loaded (default `none`); the local `chat()` helper does not forward it to the API |
| `min_answer_words` | int | Minimum answer word count (default `5`) |
| `max_answer_ratio` | float | Max answer words as a multiple of document words (default `1.5`) |
| `quality_threshold` | float | Minimum parsed quality score to keep a pair (default `0.5`) |
