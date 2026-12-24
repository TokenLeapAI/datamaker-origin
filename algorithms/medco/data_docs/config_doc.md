# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`visits`, `codes`, and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `visits` | path | Visit-level EHR JSONL |
| `codes` | path | Code catalog JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Chat temperature (default `0.0`) |
| `max_tokens` | int | Max generation tokens (default `1024`) |
| `reasoning` | string | If truthy, sent as OpenRouter `reasoning.effort` (smoke YAML `none`) |
| `alpha` | float | Laplace smoothing for conditional probabilities (paper / default `0.01`) |
| `min_support` | int | Minimum joint support for a directed signal (paper `5`; smoke YAML `2`) |
| `max_p_value` | float | Maximum chi-square p-value (paper example `0.05`; smoke YAML `1.0`) |
| `min_pmi` | float | Minimum PMI / tPMI for a directed signal (default `0.0`) |
| `min_confidence` | int | Drop LLM edges below this 0–100 confidence (default `50`) |
| `max_pairs` | int | Cap on filtered pairs sent to the LLM, highest PMI first (default `4`) |
| `target_words` | int | Target length hint for node descriptions (default `80`) |
| `domain_desc` | string | Domain blurb filled into the relation prompt |

Smoke YAML loosens `min_support` and `max_p_value` so the 10-visit fixture can emit candidate pairs. P-values are still computed and logged.
