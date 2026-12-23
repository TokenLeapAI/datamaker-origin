# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded.jsonl` | Stage 1 snapshot of input documents |
| `embeddings.json` | Vocab size and document count (vectors themselves are not written) |
| `candidate_pairs.jsonl` | Pairs with bag-of-words cosine ≥ `bi_threshold` |
| `rerank_scores.jsonl` | Candidate pairs plus `rerank_score` |
| `clusters.jsonl` | Union-find clusters |
| `kept.jsonl` | One representative document per cluster |
| `filtered.jsonl` | Non-representative cluster members |
| `run_summary.json` | End-of-run counts, thresholds, and artifact index |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

`candidate_pairs.jsonl` and `rerank_scores.jsonl` are created only when at least one candidate is appended.

## `embeddings.json`

| Field | Type | Description |
|-------|------|-------------|
| `vocab_size` | int | Size of the bag-of-words vocab (≤ 512) |
| `n` | int | Number of embedded documents |

## `candidate_pairs.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id_a` | string | First document id |
| `id_b` | string | Second document id |
| `bi_sim` | float | Bag-of-words cosine |

## `rerank_scores.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id_a` | string | First document id |
| `id_b` | string | Second document id |
| `bi_sim` | float | Bag-of-words cosine |
| `rerank_score` | float | Parsed LLM score in [0, 1], or `bi_sim` if parse failed |

## `clusters.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `cluster_id` | string | Union-find root id |
| `members` | string[] | Document ids in the cluster |
| `size` | int | `len(members)` |

## `kept.jsonl`

Input fields (`id`, `text`) plus:

| Field | Type | Description |
|-------|------|-------------|
| `cluster_members` | string[] | All ids in the cluster (order follows union-find grouping) |

The representative is `sorted(members)[0]`.

## `filtered.jsonl`

Input fields (`id`, `text`) plus:

| Field | Type | Description |
|-------|------|-------------|
| `duplicate_of` | string | Kept representative id |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `docs` | int | Input document count |
| `candidates` | int | Candidate pair count |
| `edges` | int | Pairs that cleared `rerank_threshold` |
| `clusters` | int | Cluster count |
| `kept` | int | Kept document count |
| `filtered` | int | Dropped duplicate count |
| `bi_threshold` | float | Threshold used |
| `rerank_threshold` | float | Threshold used |
| `artifacts` | string[] | Artifact filenames listed by the runner |
