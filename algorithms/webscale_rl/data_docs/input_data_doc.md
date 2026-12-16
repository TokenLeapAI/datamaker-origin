# Input data

## documents.jsonl

Each line is a JSON object:

| Field | Required | Description |
|-------|----------|-------------|
| `id` | yes | Unique document id |
| `text` | yes | Pretraining material text |
| `source` | no | Corpus tag (default `unknown`) |

## fewshot/*.jsonl

One file per domain (see `lib/domains.py`). Each line:

| Field | Required | Description |
|-------|----------|-------------|
| `original_material` | yes | Example source text |
| `persona` | yes | Example persona |
| `question` | yes | Example question |
| `answer` | yes | Example answer |
| `domain` | no | Informational; file path selects the domain |
