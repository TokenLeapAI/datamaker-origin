# Input data

## `schemas.jsonl`

One JSON object per line. Relational schemas used as Text-to-Cypher seeds.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable schema id; reused as the tuple id |
| `domain` | string | no | Domain label copied into sampled controls |
| `database_schema` | string | yes | Tables, columns, primary keys, and foreign keys |

Quick fixture: three tiny schemas under `io_data/input_data/schemas.jsonl` — library catalog, clinic appointments, and movie cast. They are stand-ins for SynSQL-2.5M, not the full dump.
