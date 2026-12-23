# Config keys (`quick.yaml`)

All keys are required. Paths are relative to the config file directory unless absolute. Output basenames are placed under a fresh `output_dir/run-<timestamp>/` at run time.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Source document JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `pairs_output` | filename | Nearest-neighbor pairs JSONL name |
| `synthetic_output` | filename | Kept synthetic documents JSONL name (`synthetic_docs.jsonl` in `quick.yaml`) |
| `rejected_output` | filename | Rejected / failed rows JSONL name |
| `run_log` | filename | Log file name |
| `prompt_synthesize` | stem | Must be `synthesize` (`prompts/synthesize.md`) |
| `prompt_judge` | stem | Must be `judge` (`prompts/judge.md`) |
| `similarity_threshold` | float | Keep NN pairs with cosine ≥ this value (in `[0, 1]`) |
| `max_pairs` | int | Max undirected pairs to synthesize (≥1) |
| `syntheses_per_pair` | int | Synthesis attempts per pair (≥1) |
| `repetition_jaccard` | float | Reject if token Jaccard vs seed or neighbor is ≥ this value (in `(0, 1]`) |
| `model` | string | Provider model id (OpenAI / OpenRouter / etc.) |
| `synth_temperature` | float | Synthesis chat temperature |
| `judge_temperature` | float | Judge chat temperature |
| `synth_max_tokens` | int | Synthesis max generation tokens |
| `judge_max_tokens` | int | Judge max generation tokens |
| `reasoning` | null/bool/str/int/map | Reasoning control; forwarded as an OpenRouter `reasoning` object when the base URL is OpenRouter |
| `workers` | int | Reserved concurrency knob (≥1); the quick-run loop is serial |
