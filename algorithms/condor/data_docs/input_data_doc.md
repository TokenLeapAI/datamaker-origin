# Input data

## `social_tags.jsonl`

One JSON object per line. Optional social-media knowledge tags merged into the World Knowledge Tree.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `path` | string | yes | Hierarchical path, e.g. `Healthcare-Fitness` |
| `theme` | string | yes | Leaf theme used in question prompts |
| `source` | string | no | Tag source label, e.g. `zhihu` or `reddit` |

Quick fixture: two tags under `io_data/input_data/social_tags.jsonl`. Depth is inferred as `path.count("-") + 1`.
