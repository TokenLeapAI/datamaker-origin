# Input data

## `samples.jsonl`

One JSON object per line. Alpaca-style stale instruction rows.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable sample id |
| `instruction` | string | no | Instruction text; blank / missing counts as absent for \(\phi_{ins}\) |
| `input` | string | no | Optional input / problem text; blank counts as absent for \(\phi_{inp}\) |
| `output` | string | no | Response text; blank counts as absent for \(\phi_{out}\) |

Quick fixture: five rows under `io_data/input_data/samples.jsonl` (`alpaca_01`–`alpaca_05`), mixing short math answers, a reasoned speed solution, an empty-input stub, and a nonsense row.
