# Config keys (`quick.yaml`)

All keys are required. Paths are relative to the config file directory unless absolute. Output basenames are placed under a fresh `output_dir/run-<timestamp>/` at run time.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Source document JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `kg_output` | filename | Per-document KG JSONL name (`document_kgs.jsonl` in `quick.yaml`) |
| `rejected_output` | filename | Rejected / failed rows JSONL name |
| `run_log` | filename | Log file name |
| `prompt_decontext` | stem | Must be `decontext` (`prompts/decontext.md`) |
| `prompt_entities` | stem | Must be `entities` (`prompts/entities.md`) |
| `prompt_propositions` | stem | Must be `propositions` (`prompts/propositions.md`) |
| `max_docs` | int | Cap on documents processed (≥1) |
| `max_chars_per_chunk` | int | Sentence-packing budget per chunk (≥32) |
| `rouge1_threshold` | float | Keep a decontextualized rewrite only if ROUGE-1 F1 vs the original chunk is ≥ this value |
| `model` | string | Provider model id (OpenAI / OpenRouter / etc.) |
| `temperature` | float | Chat temperature for decontext / entities / propositions |
| `max_tokens` | int | Max generation tokens for those calls |
| `reasoning` | null/bool/str/int/map | Loaded from YAML (quick: `none`); this package’s chat helper does not currently forward it |
| `workers` | int | Reserved concurrency knob (≥1); the quick-run loop is serial |
