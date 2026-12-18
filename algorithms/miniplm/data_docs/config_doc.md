# Config

`io_data/config/config_quick.yaml`:

| Key | Meaning |
|-----|---------|
| `documents` | Input JSONL path |
| `sampling_ratio` | Top fraction of eligible pool (paper \(\alpha\)) |
| `ref_fraction` | Fraction sampled into \(D_{\mathrm{ref}}\) |
| `model` / `temperature` / `max_tokens` / `reasoning` | Teacher OpenRouter call |
| `prompt_teacher` | Prompt stem under `prompts/` |
| `seed` | RNG for \(D_{\mathrm{ref}}\) |
