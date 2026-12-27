# Input data

## `tables.jsonl`

One JSON object per line. Flat web tables used to synthesize OData services.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Service id written through later stages |
| `table_name` | string | yes | Primary entity-set name |
| `columns` | string[] | yes | Column names; `Id` / `id` is preferred as the key |
| `rows` | object[] | yes | Sample records |
| `domain_hint` | string | no | `healthcare`, `finance`, or `logistics`; otherwise inferred from table / column keywords |

Quick fixture: three tables under `io_data/input_data/tables.jsonl` — Products (`svc-products`), Orders (`svc-orders`), and Patients (`svc-patients`).
