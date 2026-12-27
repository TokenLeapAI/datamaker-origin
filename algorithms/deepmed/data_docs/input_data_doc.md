# Input data

## `seeds.jsonl`

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Seed id |
| `name` | string | yes | Start entity name |
| `kind` | string | no | `drug` or `disease`; unused by the runner |

## `pages.jsonl`

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Page id |
| `entity` | string | yes | Entity this page describes |
| `url` | string | no | Cache URL shown in search snippets |
| `text` | string | yes | Page text |

## `existing_qa.jsonl`

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Question id |
| `question` | string | yes | Existing medical question |
| `answer` | string | yes | Gold answer |
| `options` | string[] | no | Optional choices appended during hard filtering |

Quick fixture: two seeds, six cached pages, and five QA items under `io_data/input_data/`.
