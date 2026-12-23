# Input data

## `documents.jsonl`

One JSON object per line.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id |
| `license` | string | yes for keep | License id; missing / empty is treated as not allowed |
| `modality` | string | no | Copied through to kept rows (`html`, `pdf`, `svg`, `markdown`, …) |
| `text` | string | yes for keep | Document payload; empty / whitespace-only rows are filtered |
| `image_ref` | string/null | no | Image filename or reference; copied through (may be `null`) |

Quick fixture: five mock rows under `io_data/input_data/documents.jsonl` (MIT HTML, proprietary PDF, Apache SVG, CC-BY Markdown, GPL HTML).
