# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `design_logics.jsonl` | Kept Design Logics after Jaccard dedup |
| `dlr_corpus.jsonl` | Kept synthesized questions + CoT answers |
| `rejected.jsonl` | Extract / synth / filter failures. Created only when at least one row is rejected |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

This pipeline does not write `run_summary.json`.

## `design_logics.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `logic_id` | string | `logic_{seed_question_id}` |
| `seed_question_id` | string | Source seed id |
| `summary` | string | Reusable design pattern |
| `steps` | list[string] | Ordered logic steps |
| `discipline` | string | Label from the model (default `Other`) |
| `difficulty` | string | Label from the model (default `Hard`) |

## `dlr_corpus.jsonl` (minimum)

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `{source_doc_id}__{logic_id}` |
| `source_doc_id` | string | Document id |
| `logic_id` | string | Selected logic id |
| `question` | string | Synthesized question |
| `chain_of_thought` | string | Long CoT solution |
| `answer` | string | Short final answer |

With `--include-extra-fields`, rows also include `model`, `generated_at`, `rationale`, and `source`.

## `rejected.jsonl`

Rows vary by stage. Common patterns:

| Stage / reason | Extra fields |
|----------------|--------------|
| `extract_logic` / `extract_failed` | `seed_question_id`, `error` |
| `logic_dedup` / `near_duplicate_logic` | `logic_id`, `duplicate_of` |
| `select_and_synthesize` / `synth_failed` | `source_doc_id`, `error` |
| `decontam` / `ngram_overlap` | `source_doc_id`, `question` |
| `minhash` / `near_duplicate_question` | `source_doc_id`, `question` |
| `synthesize_response` / `response_failed` | `source_doc_id`, `question`, `error` |
