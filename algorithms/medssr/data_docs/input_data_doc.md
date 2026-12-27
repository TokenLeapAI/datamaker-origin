# Input data

## `seeds.jsonl`

One JSON object per line. Seed medical questions.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable seed id |
| `question` | string | yes | Seed question text used by the filter and synthesis prompts |
| `gold` | string | no | Fixture gold letter; unused by the runner |
| `name` | string | no | Fixture source label; unused by the runner |

## `corpus.jsonl`

One JSON object per line. Knowledge notes retrieved for rare-disease synthesis.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Note id |
| `title` | string | no | Title; a query / title containment match adds a retrieval bonus |
| `text` | string | yes | Note body |

## `rare_diseases.json`

A JSON array of disease-name strings.

Quick fixture: five seeds, four corpus notes, and `["Wilson disease", "Gaucher disease", "Cystic fibrosis"]` under `io_data/input_data/`.
