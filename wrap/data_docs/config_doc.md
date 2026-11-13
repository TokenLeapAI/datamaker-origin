# Config keys

All keys are required. Paths are relative to the config file directory unless absolute.

| Key | Type | Purpose |
|-----|------|---------|
| `web_docs` | path | Input JSONL of raw web documents (C4 stand-in) |
| `output_dir` | path | Parent of per-run dirs (`run-<timestamp>/`) |
| `synthetic_output` | filename | Basename for filtered synthetic rephrases (under run dir) |
| `mixture_output` | filename | Basename for real + synthetic mixture (under run dir) |
| `run_log` | filename | Basename for the run log (under run dir) |
| `styles` | list[str] | WRAP styles to use: `easy`, `medium`, `hard`, `qa` |
| `styles_per_doc` | int (≥1) | How many styles assigned per document (round-robin) |
| `max_input_tokens` | int (≥1) | Truncate source text before rephrasing (paper: 300) |
| `real_mix_ratio` | float | Fraction of mixture that should be real (paper 1:1 → 0.5) |
| `synthetic_mix_ratio` | float | Fraction that should be synthetic; must sum with real to 1.0 |
| `model` | str | Provider model id (OpenAI / OpenRouter / etc.) |
| `temperature` | float | LLM temperature |
| `max_tokens` | int (≥1) | Max generation tokens |
| `reasoning` | null / bool / str / int / map | Reasoning control; OpenRouter object or OpenAI `reasoning_effort` |
| `workers` | int (≥1) | Thread pool size for rephrase calls |

Prompt files are selected by style name → `prompts/<style>.md` (not configured as paths).
