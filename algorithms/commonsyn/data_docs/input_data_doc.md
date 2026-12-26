# Input data

## `seeds.jsonl`

One JSON object per line. Seed concept sets used for 2-seed expansion.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable seed id |
| `concepts` | string[] | yes | Seed keywords; two anchors are sampled from this list |
| `references` | string[] | no | Optional human sentences; unused by the runner |

Quick fixture: three CommonGen-style seeds under `io_data/input_data/seeds.jsonl` — bicycle/ride/street, dog/catch/frisbee, and chef/chop/onion.

## `fewshot.jsonl`

Exemplars used by dynamic and multi-sentence generation.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `concepts` | string[] | yes | Exemplar keywords |
| `sentence` | string | yes | Exemplar sentence |

Quick fixture: three short exemplars (`dog runs across the park`, `woman sits on a bench`, `boy kicks the ball`).
