# Input data

## `seed_examples.jsonl`

Labeled seed covariates \(D_{\mathrm{Seed}}\) (also used as retrieval queries and as RetrICL “example_text”).

| Field | Required | Description |
|-------|----------|-------------|
| `id` | yes | Unique seed id |
| `text` | yes | Human-written covariate (e.g. AG News-style summary) |
| `label` | yes | Class label; must appear in `label_verbalizer` |

Quick fixture: 4 rows, one per AG News class.

## `corpus.jsonl`

Domain retrieval corpus \(\mathcal{R}\).

| Field | Required | Description |
|-------|----------|-------------|
| `id` | yes | Unique document id |
| `text` | yes | Document body (truncated to `max_doc_tokens` before indexing) |

Quick fixture: 9 short news-like articles with topical overlap to the seeds.
