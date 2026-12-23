# Input data

## `pairs.jsonl`

One JSON object per line.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable pair id |
| `image_url` | string | yes | Image locator (copied through; not fetched) |
| `text` | string | yes | Caption used for substring matching |

Quick fixture: six short captions under `io_data/input_data/pairs.jsonl` (`p1`–`p6`).

## `metadata.jsonl`

Curated concept list for substring matching.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `entry` | string | yes | Metadata concept string (matched case-insensitively as a substring of `text`) |

Quick fixture: four concepts under `io_data/input_data/metadata.jsonl` (`dog`, `cat`, `photo`, `mountain`).
