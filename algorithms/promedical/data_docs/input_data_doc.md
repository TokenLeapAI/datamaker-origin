# Input data

## `instructions.jsonl`

One JSON object per line. Source medical instructions.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable instruction id |
| `source` | string | no | Corpus label copied into preference records |
| `instruction` | string | yes | Medical question or case prompt |

Quick fixture: five short stand-ins under `io_data/input_data/instructions.jsonl`, including a near-duplicate ACS pair and a trivial abbreviation item. They are not the nine paper corpora.

## `bench.jsonl`

Holdout items used only for decontamination.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Bench item id |
| `instruction` | string | yes | Held-out instruction text |

An instruction is dropped if its whitespace-normalized lowercase text equals a bench instruction. Quick fixture: one unrelated atrial-fibrillation item.
