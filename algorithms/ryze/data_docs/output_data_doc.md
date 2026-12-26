# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded.jsonl` | Stage 1 snapshot of input papers |
| `layout.jsonl` | Kept papers after title-signature dedup |
| `bound.jsonl` | Figure / table evidence bundles |
| `extracted.jsonl` | HTML tables and figure structure strings |
| `cleansed.jsonl` | Three-pass cleansed evidence |
| `cleanse_dropped.jsonl` | Bundles dropped as inconsistent or hallucinated |
| `questions.jsonl` | Generated questions |
| `qa_raw.jsonl` | Questions plus grounded answers and evidence |
| `filter_decisions.jsonl` | Keep / drop reasons |
| `augmented_qa.jsonl` | Weak-category extra QA |
| `final.jsonl` | Evidence-enriched QA records |
| `run_summary.json` | Counts, model, artifact index |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

If `final.jsonl` is empty, the run exits with code 1.

## Evidence element

| Field | Type | Description |
|-------|------|-------------|
| `paper_id` / `element_id` / `kind` / `label` | mixed | Figure or table identity |
| `caption` / `visual` / `structure` | string | Caption, OCR / table text, and extracted structure |
| `referring` | string[] | Paragraphs that mention the element |
| `page` | int | Layout page when present |
| `repairs` | string[] | Cleansing repair notes |

## `qa_raw.jsonl` / `augmented_qa.jsonl` / `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `paper_id` / `element_id` | string | Source paper and element |
| `category` | string | `FigQA` or `TableQA` on the smoke path |
| `question` / `answer` | string | Synthesized QA |
| `evidence` | object | `visual`, `caption`, `structure`, `referring` |
| `prompt` | string | Evidence-conditioned prompt used for training-style export |
| `id` | string | Present on `final.jsonl` (`ryze-1`, …) |
| `model` / `generated_at` | string | Present on `final.jsonl` |

## `filter_decisions.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `question` | string | Candidate question |
| `keep` | bool | Whether the item survived |
| `reasons` | string[] | `empty_answer`, `duplicate_question`, `benchmark_overlap`, `ungrounded_answer` |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `loaded` / `papers_kept` / `elements` / `qa_raw` / `final` | int | Stage counts |
| `model` | string | Model id |
| `artifacts` | string[] | Artifact filenames listed by the runner |
