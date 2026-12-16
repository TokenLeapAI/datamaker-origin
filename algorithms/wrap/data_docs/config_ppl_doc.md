# Config keys (PPL eval)

Used by `eval_perplexity.py` with `io_data/config/ppl_quick.yaml`. All keys are required. Paths are relative to the config file directory unless absolute.

| Key | Type | Purpose |
|-----|------|---------|
| `pile_val` | path | Input JSONL of Pile-like validation documents |
| `output_dir` | path | Parent of per-run dirs (`run-ppl-<timestamp>/`) |
| `perplexity_output` | filename | Basename for JSON report (under run dir) |
| `run_log` | filename | Basename for the eval log (under run dir) |
| `model_name` | str | Hugging Face causal LM id (default `EleutherAI/pythia-160m`) |
| `max_length` | int (≥2) | Sliding-window context length in tokens |
| `stride` | int (≥1) | Window stride; must be ≤ `max_length` |
| `device` | str | `auto`, `cpu`, `cuda`, or `mps` |