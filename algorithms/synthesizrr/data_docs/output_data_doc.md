# Output data

Each run writes under `io_data/output_data/run-<timestamp>/`.

## `retrieval.jsonl`

One row per (seed, retrieved doc) before / after keep decision.

| Field | Description |
|-------|-------------|
| `seed_id`, `seed_text`, `label` | Query seed |
| `corpus_id`, `retrieved_text` | Retrieved document |
| `rank` | 1-based TF-IDF rank |
| `score` | Cosine similarity |
| `kept_for_synthesis` | Whether doc passed filter and counted toward \(K\) |

## `retricl.jsonl`

RetrICL demonstration pairs \((r_k, x)\).

| Field | Description |
|-------|-------------|
| `seed_id`, `seed_text`, `label` | Seed covariate \(x\) |
| `corpus_id`, `retrieved_text` | Retrieved document \(r_k\) |
| `score`, `rank` | Retrieval metadata |

## `synthetic.jsonl`

Final synthetic dataset \(\mathcal{D}_{\mathrm{Synth}}\).

**Minimum fields:**

| Field | Description |
|-------|-------------|
| `id` | `{seed_id}__{corpus_id}` |
| `text` | Synthetic covariate \(\tilde{x}\) |
| `label` | Target label \(y\) (from seed) |
| `seed_id`, `corpus_id` | Provenance |
| `retrieval_score`, `retrieval_rank` | Retrieval metadata |

**With `--include-extra-fields`:** also `model`, `generated_at`, `seed_text`, `retrieved_text`, `num_shots`.

## `run.log`

Stage logs (and full LLM I/O when `--print-llm-io`).
