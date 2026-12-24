# Input data

## `english.jsonl`

One JSON object per line. Knowledge-rich English seeds for SynTrans.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id |
| `text` | string | yes | English passage to translate |

Quick fixture: three short science paragraphs under `io_data/input_data/english.jsonl` (photosynthesis, water cycle, vaccination).

## `noisy.jsonl`

Noisy target-language documents to score and filter.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id |
| `lang` | string | no | Language code copied onto ranked / final rows |
| `text` | string | yes | Target-language document |

Quick fixture: six Swahili rows — three clean encyclopedia-style docs and three spam / boilerplate docs.
