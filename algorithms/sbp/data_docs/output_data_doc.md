# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `pairs.jsonl` | Stage 2 nearest-neighbor pairs |
| `synthetic_docs.jsonl` | Kept synthetic companion documents (config key `synthetic_output`) |
| `rejected.jsonl` | Synthesis failures, repetition rejects, and judge rejects |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

## `pairs.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `doc1_id` | string | Lower-index document id in the undirected pair |
| `doc2_id` | string | Higher-index document id in the undirected pair |
| `similarity` | float | TF-IDF cosine used as the pair score |

Synthesis uses `doc1_id` as the seed and `doc2_id` as the neighbor.

## `synthetic_docs.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `{seed_id}__synth{k}` |
| `seed_id` | string | Seed document id |
| `neighbor_id` | string | Neighbor document id |
| `similarity` | float | Pair cosine |
| `title` | string | Synthesizer title |
| `core_concept` | string | Abstracted concept from the seed |
| `text` | string | Synthetic document body |
| `model` | string | Generator model id |
| `generated_at` | string | UTC ISO timestamp |

## `rejected.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `stage` | string | `synthesize`, `repetition`, or `judge` |
| `seed_id` | string | Seed document id |
| `error` | string | Present on synthesis / judge call failures |
| `text` | string | Present on repetition / judge rejects |
| `judge` | object | Present on judge rejects (`relevant`, `factual_ok`, `rationale`) |
