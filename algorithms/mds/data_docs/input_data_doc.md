# Input data

## `dialogues.jsonl`

One JSON object per line. Multi-turn conversations.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `conv_id` | string | no | Dialogue id; falls back to `id` or the row index |
| `messages` | object[] | no | Preferred turn list. Each turn needs `role` and `content` or `text` |
| `dialog` | object[] | no | Alternate turn list |
| `conversation` | object[] | no | Alternate turn list |

Rows with no user turn are dropped.

Quick fixture: eight dialogues under `io_data/input_data/dialogues.jsonl` — `bank-1` … `bank-4` and `help-1` … `help-4`.
