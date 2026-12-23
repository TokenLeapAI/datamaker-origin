# Config keys (`quick.yaml`)

Paths are relative to the config file directory unless absolute. Output files are written under a fresh `output_dir/run-<timestamp>/` at run time.

`documents` and `output_dir` are required. Other keys fall back to `lib/config.py` defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Input JSONL of web documents |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log basename placed in the run dir (default `run.log`) |
| `math_threshold_latex` | float | Min math-token score when LaTeX markers are present (YAML `0.05`; code default `0.17`) |
| `math_threshold_plain` | float | Min math-token score when no LaTeX markers (YAML `0.15`; code default `0.8`) |
| `ppl_threshold` | float | Max unigram perplexity vs the proof seed (YAML `50.0`; code default `15.0`) |
| `dedup_jaccard` | float | Near-dup drop if 5-char shingle Jaccard ≥ this value (default `0.7`) |
