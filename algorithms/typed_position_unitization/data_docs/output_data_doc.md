# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_sentences.jsonl` | Stage 1 kept sentences after discontinuous / negative filters |
| `filter_decisions.jsonl` | Per-id `dropped_discontinuous` and `keep` |
| `typed_positions.jsonl` | Gold spans with a `♦` marker |
| `mass_positions.jsonl` | Mass typed positions with a `♦` marker |
| `inferred_spans.jsonl` | Kept inferred mass spans after marker coverage and token expansion |
| `span_filter.jsonl` | Raw inferred span text and keep flag |
| `merged.jsonl` | Gold documents plus gold-like documents |
| `silver.jsonl` | Unlabeled sentences with prompted NER spans |
| `final.jsonl` | `merged` concatenated with `silver` |
| `run_summary.json` | Load / typed / inferred / merge / silver / final counts and model |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

If no mass span is inferred, or `final.jsonl` is empty, the run exits with code 1.

## Span object

| Field | Type | Description |
|-------|------|-------------|
| `start` / `end` | int | Character offsets; `end` is exclusive |
| `type` | string | Concept type |
| `text` | string | Surface span |

## `typed_positions.jsonl` / `mass_positions.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `{doc_id}-p{index}` |
| `doc_id` | string | Parent sentence id |
| `text` | string | Unmarked sentence |
| `marked_text` | string | Sentence with `♦` inserted |
| `marker_index` | int | Insertion offset of `♦` in the unmarked sentence |
| `type` | string | Concept type |
| `gold_start` / `gold_end` / `gold_text` | int / int / string | Present on gold typed positions only |

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Sentence id |
| `text` | string | Sentence text |
| `spans` | object[] | Gold, inferred, or silver spans |
| `source` | string | `gold`, `gold_like`, or `silver` |
| `model` / `generated_at` | string | Provenance |
