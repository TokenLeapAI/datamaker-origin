# Input data

## `sentences.jsonl`

One JSON object per line. Source sentences for diversity sampling.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable sentence id |
| `text` | string | yes | Raw sentence text |
| `source` | string | no | Optional corpus tag such as `wiki` or `opus`; copied through load/normalize, not used by the sampler |

Quick fixture: 16 short French sentences under `io_data/input_data/sentences.jsonl`, mixing Wikipedia-style and OPUS-style lines. Several rows contain numbers, a URL, a path, an HTML tag, or an emoticon so normalization can fire.
