# Input data

## `documents.jsonl`

One JSON object per line.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Unique document id |
| `text` | string | yes | Pretraining material text |
| `source` | string | no | Corpus tag (default `unknown`) |

Quick fixture: three documents under `io_data/input_data/documents.jsonl` (Wikipedia biography, Linux HOWTO, textbook photosynthesis paragraph).

## `fewshot/*.jsonl`

One file per domain (see `lib/domains.py`). Each line:

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `original_material` | string | yes | Example source text |
| `persona` | string | yes | Example persona |
| `question` | string | yes | Example question |
| `answer` | string | yes | Example answer |
| `domain` | string | no | Informational; file path selects the domain |

Quick fixture: truncated domain files under `io_data/input_data/fewshot/`.
