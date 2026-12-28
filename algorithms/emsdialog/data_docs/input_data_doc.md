# Input data

## `epcrs.jsonl`

One JSON object per line. Structured ePCRs using the official field names.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `case_id` | string | yes | Stable case id. Rows without `case_id` or `Call Type` are skipped |
| `Call Type` | string | yes | Dispatch call type |
| `Chief Complaint` | string | no | Chief complaint |
| `Vital` | string | no | Multi-line vitals block |
| `Pain` | string | no | Pain score / description |
| `Procedure` | string | no | Timed interventions |
| `Current Taken Medication` | string | no | Home medications |
| `Medical/Surgical History` | string | no | History |
| `Allergies` | string | no | Allergies |
| `Medic Note` | string | no | Free-text medic note; used for NER |
| `Narrative` | string | no | Free-text narrative; used for NER and GCS |
| `Protocols` | string | no | Protocol / diagnosis label copied to `final.jsonl` as `protocol` |
| `Time-series` | string | no | Timed vitals |
| `Age` / `Gender` | string | no | Demographics |
| `gcs_total` | int | no | Preferred GCS. If missing, the runner regex-searches `GCS` in the rendered ePCR and defaults to 15 |

Quick fixture: two synthetic ePCRs under `io_data/input_data/epcrs.jsonl` — conscious chest pain (`syn-001`, GCS 15) and altered mental status (`syn-002`, GCS 6).

## `topic_flow_rules.json`

Adjacency list from topic name to allowed next topics. Used by the topic-flow checker. The smoke file is a reconstructed EMS flow covering Dispatch through Handoff.
