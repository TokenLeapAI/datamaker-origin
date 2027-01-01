# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`questions`, `respondents`, and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `questions` | path | Survey question JSONL |
| `respondents` | path | Respondent JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Chat model id for question refinement (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Refine temperature (default / smoke YAML `0.0`) |
| `max_tokens` | int | Max refine tokens (default / smoke YAML `256`) |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `max_options` | int | Maximum non-`Refused` options (default / smoke YAML `10`) |
| `dedup_threshold` | float | Cosine threshold for question dedup (default / smoke YAML `0.87`) |
| `embed_model` | string | Embedding model id (default `openai/text-embedding-3-small`) |
| `attributes` | list or comma string | Respondent fields used as subpopulation axes (default `SEX`, `AGE`, `POLPARTY`) |
| `seed` | int | Loaded and passed to `random.seed`; the current runner does not sample with it (default / smoke YAML `42`) |

If the embeddings call fails, dedup falls back to bag-of-words cosine on the refined question text.
