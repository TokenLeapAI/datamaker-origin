# Config keys (`quick.yaml`)

Paths are relative to the config file directory unless absolute. Output files are written under a fresh `output_dir/run-<timestamp>/` at run time.

Required keys (no loader default): `code_docs`, `math_docs`, `decontam_refs`, `output_dir`, `filtered_output`, `sgcr_output`, `scor_output`, `math_output`, `kept_output`, `run_log`, `prompt_sgcr`, `prompt_scor`, `prompt_math`. Other keys fall back to `lib/config.py` defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `code_docs` | path | Python snippet JSONL |
| `math_docs` | path | Math document JSONL |
| `decontam_refs` | path | Benchmark / eval reference JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `filtered_output` | filename | Filtered JSONL name |
| `sgcr_output` | filename | SGCR JSONL name |
| `scor_output` | filename | SCOR JSONL name |
| `math_output` | filename | Math rewrite JSONL name (YAML `math_rewritten.jsonl`) |
| `kept_output` | filename | Combined kept JSONL name |
| `run_log` | filename | Log file name |
| `prompt_sgcr` | stem | Prompt under `prompts/` |
| `prompt_scor` | stem | Prompt under `prompts/` |
| `prompt_math` | stem | Prompt under `prompts/` |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Chat temperature (default `0.2`) |
| `max_tokens` | int | Max generation tokens (default `1200`) |
| `reasoning` | string | Loaded from YAML (default `none`); rewrite call sites pass it, but `chat()` does not accept a `reasoning` argument |
| `min_pylint_score` | float | Heuristic style threshold (default `7.0`); scores below this are logged and still rewritten |
| `use_pylint` | bool | Loaded (default `false`); current `run.py` always uses the heuristic scorer |
| `decontam_jaccard` | float | Drop if token Jaccard vs any ref is ≥ this value (default `0.8`) |
| `max_code` | int | Prefix length of `code_docs` to process (default `3`) |
| `max_math` | int | Prefix length of `math_docs` to process (default `2`) |
