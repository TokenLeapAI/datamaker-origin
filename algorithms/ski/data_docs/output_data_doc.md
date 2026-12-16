# Output data

Each run writes under `io_data/output_data/run-<timestamp>/`.

## Pair modes (`ski_q.jsonl`, `ski_qc.jsonl`, `ski_qa.jsonl`, `ski_qca.jsonl`, `ski_qa_asm.jsonl`, `ski_qca_asm.jsonl`)

| Field | Required | Type | Notes |
|-------|----------|------|-------|
| `id` | yes | string | Stable resume key (`doc:mode:n{k}:{index}`) |
| `doc_id` | yes | string | Source document |
| `mode` | yes | string | Ski mode label |
| `ngram` | yes | int | Generating \(n\) |
| `question` | yes | string | Synthetic question |
| `index` | yes | int | Position within that (doc, ngram) |
| `context` | mode-dependent | string | Present for `qc`, `qca`, `qca-asm` |
| `answer` | mode-dependent | string | Present for `qa`, `qca`, `qa-asm`, `qca-asm` |
| `model` | extra | string | With `--include-extra-fields` |
| `generated_at` | extra | string | ISO UTC timestamp |
| `windows` | extra | list[str] | \(n\)-gram windows used for the call |

`qa-asm` / `qca-asm` files contain the union of pairs across all configured `ngrams`.

## Assemble article mode (`ski_qc_asm.jsonl`)

| Field | Required | Type | Notes |
|-------|----------|------|-------|
| `id` | yes | string | `{doc_id}:qc-asm` |
| `doc_id` | yes | string | Source document |
| `mode` | yes | string | Always `qc-asm` |
| `ngrams` | yes | list[int] | Configured \(n\) list |
| `text` | yes | string | Joined `question + context` pairs |
| `pair_count` | yes | int | Number of QC pairs assembled |
| `model` / `generated_at` | extra | | With `--include-extra-fields` |

## `run.log`

Timestamped stage log for the run (and optional full LLM I/O when `--print-llm-io`).
