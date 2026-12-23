# Input data

## `clusters.jsonl`

One JSON object per line. Clusters with fewer than two documents are skipped.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Cluster id (written as `cluster_id` on outputs) |
| `task` | string | no | Informational task tag (fixture: `general_qa`); unused by the synthesis loop |
| `documents` | list | yes | Documents in the cluster |
| `documents[].id` | string | yes | Document id |
| `documents[].text` | string | yes | Document text |

The questioner sees the first `n_question_docs` documents. The responder sees the full `documents` list.

Quick fixture: two clusters under `io_data/input_data/clusters.jsonl` (`cluster_aurora`, `cluster_harbor`), each with three short documents.
