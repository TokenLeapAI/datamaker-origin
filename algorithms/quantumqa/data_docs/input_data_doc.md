# Input data

## `sources.jsonl`

One JSON object per line. Source notes used to extract theorem seeds.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable source id |
| `source` | string | no | Source label filled into the extract prompt |
| `text` | string | yes | Note text (textbook-style passage) |

Quick fixture: three short original notes under `io_data/input_data/sources.jsonl` — infinite square well, quantum harmonic oscillator, and qubit normalization / measurement. They are smoke stand-ins, not Griffiths or Nielsen & Chuang dumps.
