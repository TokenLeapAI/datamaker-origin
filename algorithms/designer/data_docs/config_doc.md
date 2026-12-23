# Config keys (`quick.yaml`)

Paths are relative to the config file directory unless absolute. All keys are required. Output names must be basenames.

| Key | Type | Description |
|-----|------|-------------|
| `questions` | path | Seed exam question JSONL |
| `documents` | path | Source document JSONL |
| `benchmarks` | path | Decontamination string JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `corpus_output` | filename | Kept DLR corpus JSONL name (`dlr_corpus.jsonl`) |
| `logics_output` | filename | Design logics JSONL name (`design_logics.jsonl`) |
| `rejected_output` | filename | Rejected / failed rows JSONL name |
| `run_log` | filename | Log file name |
| `prompt_extract_logic` | string | Must be `extract_logic` |
| `prompt_select_and_synthesize` | string | Must be `select_and_synthesize` |
| `prompt_synthesize_response` | string | Must be `synthesize_response` |
| `logic_dedup_threshold` | float | Jaccard threshold in (0, 1] for logic dedup |
| `retrieve_k` | int | Top logics retrieved per document (≥1) |
| `minhash_threshold` | float | MinHash Jaccard threshold in (0, 1] for question near-dup |
| `decontam_ngram` | int | n-gram size for benchmark overlap (≥1) |
| `model` | string | Provider model id (OpenAI / OpenRouter / etc.) |
| `extract_temperature` | float | Temperature for logic extraction |
| `synth_temperature` | float | Temperature for question synthesis |
| `response_temperature` | float | Temperature for CoT / answer synthesis |
| `extract_max_tokens` | int | Max tokens for logic extraction (≥1) |
| `synth_max_tokens` | int | Max tokens for question synthesis (≥1) |
| `response_max_tokens` | int | Max tokens for response synthesis (≥1) |
| `reasoning` | null/bool/str/int/map | Reasoning control; OpenRouter object or OpenAI `reasoning_effort` |
| `workers` | int | Accepted (≥1); the pipeline runs serially |
