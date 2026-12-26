# Input data

## `kg.json`

JSON object describing the training graph.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `entities` | string[] | yes | Entity names; used for frequency normalization |
| `attributes` | string[] | yes | Attribute vocabulary |
| `entity_attributes` | object | yes | Entity → attribute list; seeds the 2-hop neighborhood |
| `triples` | array | yes | `[head, relation, tail]` facts |
| `exclusive_groups` | array | no | Attribute groups that must have exactly one member on during sampling |
| `functional_relations` | string[] | no | Relations that may not contradict known tails |

Quick fixture: a respiratory KG with Viral Pneumonia, Influenza, Asthma, and related findings / treatments.

## `schema.json`

JSON Schema object used after generation.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `required` | string[] | no | Required record keys |
| `properties` | object | no | Per-key `type` and optional `enum` |

Quick fixture: object with required `entity`, `condition_type` (`acute` or `chronic`), `attributes`, and `facts`.
