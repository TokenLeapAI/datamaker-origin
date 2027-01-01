# Input data

## `documents.jsonl`

One JSON object per line. Source passages for single-hop and multi-hop QA.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id |
| `content` | string | yes | Passage text |

Quick fixture: four Northwind Labs paragraphs under `io_data/input_data/documents.jsonl` (`d1` founding / RiverPulse, `d2` CascadeAlert, `d3` Portland office, `d4` Seattle contract).
