# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `rubrics.jsonl` | Final rubric and influence proxy for kept docs |
| `qa_sft.jsonl` | Kept synthetic QA rows (`qa_output` in `quick.yaml`) |
| `rejected.jsonl` | Validity failures and pipeline errors |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

This pipeline does not write `run_summary.json`.

## `rubrics.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `doc_id` | string | Source document id |
| `domain` | string | Domain used for generation |
| `rubric` | object | Keys `Prompt-related`, `Response-related`, `Prompt-Response alignment`, `Technical/trainability aspects` (strings) |
| `influence_proxy` | float | Max TF-IDF cosine vs validation Q+A |

## `qa_sft.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `{source_doc_id}__qa` |
| `source_doc_id` | string | Source document id |
| `domain` | string | Domain used for generation |
| `influence_proxy` | float | Final influence proxy after optional refine |
| `messages` | list[object] | Chat turns (`role`, `content`); user / assistant required |
| `question` | string | User-turn content |
| `answer` | string | Assistant-turn content |
| `model` | string | Config `model` |
| `generated_at` | string | UTC ISO timestamp |

Validity requires `len(question) >= 8`, `len(answer) >= 8`, and `question.lower() != answer.lower()`.

## `rejected.jsonl`

Every row includes `stage`. Remaining fields depend on that stage:

| Stage | Fields |
|-------|--------|
| `validity` | `stage`, `doc_id`, `qa` (`messages`, `question`, `answer`) |
| `validity_after_refine` | `stage`, `doc_id` |
| `pipeline` | `stage`, `doc_id`, `error` |
