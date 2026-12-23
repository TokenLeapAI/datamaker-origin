# Config keys (`quick.yaml`)

Paths are relative to the config file directory unless absolute. All keys are required. Output names must be basenames.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Math page JSONL |
| `benchmarks` | path | Decontamination reference JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `cleaned_output` | filename | Cleaned-page JSONL name (`cleaned.jsonl`) |
| `corpus_output` | filename | Kept corpus JSONL name (`corpus.jsonl`) |
| `rejected_output` | filename | Rejected / failed rows JSONL name |
| `run_log` | filename | Log file name |
| `prompt_clean` | string | Must be `clean` |
| `prompt_quality` | string | Must be `quality` |
| `min_quality` | int | Keep pages with quality `score >= min_quality` (≥1) |
| `minhash_threshold` | float | Drop near-duplicates at or above this MinHash Jaccard |
| `decontam_threshold` | float | Drop pages whose TF-IDF cosine vs any benchmark is at or above this |
| `model` | string | Provider model id (OpenAI / OpenRouter / etc.) |
| `clean_temperature` | float | Temperature for the clean stage |
| `quality_temperature` | float | Temperature for the quality stage |
| `clean_max_tokens` | int | Max tokens for clean (≥1) |
| `quality_max_tokens` | int | Max tokens for quality (≥1) |
| `reasoning` | null/bool/str/int/map | Validated (`max`/`xhigh`/`high`/`medium`/`low`/`minimal`/`none`, or bool/int/map). Unused by this package’s chat calls |
| `workers` | int | Accepted (≥1); the pipeline processes documents serially |
