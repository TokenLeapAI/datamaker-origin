# Input data

## `articles.jsonl`

One JSON object per line. Wikipedia-style articles.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable article id |
| `title` | string | no | Article title; copied through unchanged |
| `lang` | string | yes | Edition code; grouping key for script filter, dedup, and tiers |
| `text` | string | yes | Article body |

Quick fixture: 13 rows under `io_data/input_data/articles.jsonl` covering German, Yoruba, Cherokee, and Cebuano. The fixture includes three identical Yoruba index pages, one Cherokee article with a Latin clause, one English-only Cherokee stub, and one Cebuano near-duplicate.

## `wiki_mappings.json`

JSON object keyed by language code.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `scripts` | string[] | yes | ISO-15924 script codes used by the filter (`Latn`, `Cher`, …) |
| `language` | string | no | Display name written into `edition_stats.jsonl` |
| `alpha3` | string | no | ISO-639-3 code; unused by the runner |

If `lang` is missing from the map, the runner logs a warning and falls back to `Latn`.

Quick fixture: mappings for `ceb`, `yo`, `chr`, and `de`.
