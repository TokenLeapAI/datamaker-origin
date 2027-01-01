# Input data

## `gold.jsonl`

One JSON object per line. **Fictional** clinical-style notes with gold PII spans. Do not put real PHI in this file.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable note id |
| `split` | string | yes | `train`, `val`, or `test` |
| `text` | string | yes | Note text |
| `entities` | object[] | yes for gazetteer | Gold spans with `label`, `text`, `start`, `end`. The runner matches gazetteer strings and does not read `start` / `end` |

Entity labels used by this package: `PERSON`, `DATE`, `LOCATION`, `PHONE`, `ID`.

Quick fixture: five invented notes under `io_data/input_data/gold.jsonl` (`g1`–`g2` train, `g3`–`g4` val, `g5` test). Names, clinics, phones, and record ids are made up.
