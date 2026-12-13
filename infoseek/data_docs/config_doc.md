# Config

See `io_data/config/config_quick.yaml`.

| Key | Role |
|-----|------|
| `wiki_pages` | Tiny wiki fixture |
| `max_items` / `root_titles` | How many / which roots to synthesize |
| `max_iters` | Planner/Browser loop cap |
| `min_hops` | Keep trees with `hop_num >= min_hops` |
| `min_page_chars` / `page_max_chars` | Linked-page validity + truncate stand-in |
| `model` / `*_temperature` / `*_max_tokens` / `reasoning` | OpenRouter LLM settings |
