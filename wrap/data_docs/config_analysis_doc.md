# Config keys (Appendix C analysis)

Used by `eval_analysis.py` with `io_data/config/analysis_quick.yaml`. All keys are required. Paths are relative to the config file directory unless absolute.

| Key | Type | Purpose |
|-----|------|---------|
| `real_docs` | path | Real web JSONL (`id`, `text`) to pair against |
| `synthetic` | path | Synthetic rephrase JSONL (`id`, `style`, `text`, `source_id`) |
| `output_dir` | path | Parent of per-run dirs (`run-analysis-<timestamp>/`) |
| `analysis_output` | filename | Basename for JSON report (under run dir) |
| `run_log` | filename | Basename for the analysis log (under run dir) |
| `embedding_model` | str | HF encoder id (default `princeton-nlp/sup-simcse-bert-base-uncased`) |
| `device` | str | `auto`, `cpu`, `cuda`, or `mps` (quick config uses `cpu` to avoid MPS teardown hangs on tiny fixtures) |
| `remove_outliers` | bool | Drop values beyond `outlier_z` std (paper Appendix C) |
| `outlier_z` | float (≥0) | Z-score threshold (paper uses 2) |
