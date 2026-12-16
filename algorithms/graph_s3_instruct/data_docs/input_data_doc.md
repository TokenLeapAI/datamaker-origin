# Input data

## `graph_triples.jsonl`

One triple per line.

| Field | Required | Type | Notes |
|-------|----------|------|-------|
| `head` | yes | string | Entity |
| `relation` | yes | string | Relation label |
| `tail` | yes | string | Entity or literal |

Duplicates (same formatted triple) are skipped.

## `qa_seeds.jsonl`

| Field | Required | Type | Notes |
|-------|----------|------|-------|
| `id` | yes | string | Unique seed id |
| `question` | yes | string | Natural-language question |
| `answers` | yes | list[str] | Ground-truth answer set |
| `question_entities` | yes | list[str] | Entities mentioned in the question (Explore starts here) |

Fixture mirrors MetaQA-style movie questions from the paper’s Appendix C/D examples.
