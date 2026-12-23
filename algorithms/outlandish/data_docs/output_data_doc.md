# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `kept.jsonl` | One generated + elaborated sample per keyword × category × sample |
| `run_summary.json` | Keyword count, kept count, category list |
| `run.log` | Generation logs (and full LLM I/O if `--print-llm-io`) |

## `kept.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `o{i}` in generation order, starting at `o0` |
| `keyword` | string | Source keyword |
| `theme` | string \| null | Copied from the keyword row |
| `category` | string | Category label used for generation |
| `text` | string | LLM paragraph from `prompts/generate.md` |
| `elaborated` | string | LLM stepping-stone rewrite from `prompts/elaborate.md` |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `keywords` | int | Number of keyword rows |
| `kept` | int | Number of written samples |
| `categories` | list | Category labels from config |
