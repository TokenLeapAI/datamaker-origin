# Input data

## `target.jsonl`

One JSON object per line. These rows stand in for the paper’s small target-task distribution \(D_R\).

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable target id |
| `text` | string | yes | Target text (empty string is allowed; the embedder treats missing `text` as `""`) |

Quick fixture: two short biomedical lines under `io_data/input_data/target.jsonl` (`t1`, `t2`).

## `candidates.jsonl`

Unlabeled warm-up pool standing in for \(D_S\).

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable candidate id |
| `text` | string | yes | Candidate text |

Quick fixture: five mixed-domain lines under `io_data/input_data/candidates.jsonl` (`c1`–`c5`): cake recipe, PubMed-style oncology note, sports recap, cancer immunotherapy note, travel guide.
