# Config keys (`quick.yaml`)

| Key | Type | Meaning |
|-----|------|---------|
| `seed_data` | path | Seed JSONL (relative to config dir unless absolute) |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `curated_output` | filename | Curated corpus JSONL basename |
| `rejects_output` | filename | Reject report JSONL basename |
| `run_log` | filename | Log basename inside the run dir |
| `prompt_ocr_correct` | name | Prompt key → `prompts/ocr_correct.md` |
| `prompt_segment` | name | Prompt key → `prompts/segment.md` |
| `prompt_toxicity` | name | Prompt key → `prompts/toxicity.md` |
| `digit_density_threshold` | float `[0,1]` | Reject Open Code docs at/above this digit fraction (paper 0.75) |
| `ocr_quality_threshold` | float `[0,1]` | Correct OCR when heuristic quality is below this |
| `toxicity_max_severity` | int `0–3` | Reject if any Celadon-style dimension exceeds this |
| `model` | string | Provider model id (OpenAI / OpenRouter / etc.) |
| `ocr_temperature` | float | OCR correction temperature |
| `segment_temperature` | float | Segmentation temperature |
| `toxicity_temperature` | float | Toxicity scoring temperature |
| `ocr_max_tokens` | int | OCR max tokens |
| `segment_max_tokens` | int | Segmentation max tokens |
| `toxicity_max_tokens` | int | Toxicity max tokens |
| `reasoning` | null/bool/str/int/map | Reasoning control; OpenRouter object or OpenAI `reasoning_effort` |
| `workers` | int | Reserved; pipeline runs sequentially in quick mode |
| `random_seed` | int/null | RNG seed (`null` generates at runtime) |
