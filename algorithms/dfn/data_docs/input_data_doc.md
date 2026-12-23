# Input data

## `documents.jsonl`

One JSON object per line.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable pair id |
| `image_caption` | string | no | Caption stand-in for the image side (missing treated as empty) |
| `text` | string | no | Paired text / alt-text side (missing treated as empty) |

Quick fixture: six pairs under `io_data/input_data/documents.jsonl` (three aligned caption/text pairs and three mismatched or spam texts).
