# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `chunks.jsonl` | Paragraph chunks |
| `chunk_concepts.jsonl` | Per-chunk extracted concepts |
| `doc_concepts.json` | Fused document-level concepts and `k` |
| `stems.jsonl` | Concept stems with evidence sentences |
| `qa_single.jsonl` | Single-stem QA before distractors |
| `qa_multi.jsonl` | Multi-stem QA before distractors |
| `qa_with_contexts.jsonl` | QA plus supportive, distractive, and irrelevant contexts |
| `eval.jsonl` | Eval-split rows |
| `final.jsonl` | Train rows followed by eval rows |
| `run_summary.json` | Counts, document concepts, model |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

If `final.jsonl` is empty, the run exits with code 1.

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `ragen-1`, … |
| `split` | string | `train` or `eval` |
| `question` / `answer` | string | Generated QA |
| `level` | string | Bloom-style or prompt level string |
| `contexts` | object[] | `{type, evidence_ids, text}` rows. Types include `fully_supportive`, `partial_supportive`, `distractive`, and `irrelevant` |
| `metadata` | object | `concept`, `doc_idx`, `ev_idxs`, `kind` (`single` or `multi`) |
| `model` / `generated_at` | string | Provenance |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `chunks` / `stems` / `single` / `multi` / `final` | int | Stage counts |
| `doc_concepts` | string[] | Fused concepts |
| `model` | string | Model id |
