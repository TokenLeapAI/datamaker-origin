# Input data

## `ehr_visits.jsonl`

One JSON object per line. Each row is one hospitalization / visit.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `patient_id` | string | yes | Patient id; visits are grouped and ordered by `visit_index` |
| `visit_id` | string | yes | Visit id |
| `visit_index` | int | yes | 1-based order within the patient; used for next-visit transitions |
| `codes` | string[] | yes | Code ids present on the visit; duplicates are ignored; unknown ids are dropped |

Quick fixture: 10 visits from 5 patients under `io_data/input_data/ehr_visits.jsonl`.

## `codes.jsonl`

Code catalog. Pair stats only use ids that appear here.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Code id, e.g. `dx:108`, `rx:C09AA`, `px:45` |
| `type` | string | yes | `dx`, `rx`, or `px` |
| `name` | string | yes | Display name |
| `parent_id` | string | no | Hierarchy parent id |
| `parent_name` | string | no | Hierarchy parent name; filled into the relation prompt |

Quick fixture: 7 codes (diagnoses, drugs, one procedure).
