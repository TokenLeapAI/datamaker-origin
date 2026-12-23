# Input data

## `keywords.jsonl`

One JSON object per line.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Keyword row id (loaded; generation uses `keyword` / `theme`) |
| `keyword` | string | yes | Central token that every generated paragraph must include |
| `theme` | string | no | Theme label copied onto output rows (`k.get("theme")`) |

Quick fixture: three keywords under `io_data/input_data/keywords.jsonl` (`cerulean` / colors, `Tashkent` / places, `beekeeper` / jobs).
