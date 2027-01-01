# Input data

## `alpaca.jsonl`

One JSON object per line. Instruction-tuning rows to filter.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable row id |
| `instruction` | string | yes | User instruction |
| `input` | string | no | Optional extra input; empty string uses the no-input generation prompt |
| `output` | string | yes | Gold / target response used by SEI |

Quick fixture: five rows under `io_data/input_data/alpaca.jsonl`. `a1` and `a3` have empty `input`. `a4` is a deliberately unfamiliar fictional item.
