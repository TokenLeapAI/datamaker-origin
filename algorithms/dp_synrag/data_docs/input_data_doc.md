# Input data

## `private_docs.jsonl`

One JSON object per line. Private records that should not be retrieved verbatim.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id |
| `text` | string | no | Private note text. Used when present |
| `name` | string | no | MovieLens-style user name if `text` is empty |
| `profile` | string | no | MovieLens-style profile if `text` is empty |
| `favorites` | string[] | no | Favorite titles joined into the converted text |

Rows whose converted text is empty are skipped.

Quick fixture: five rows under `io_data/input_data/private_docs.jsonl` — four fictitious medical notes (`med-1` … `med-4`) and one MovieLens-style profile (`ml-1`).
