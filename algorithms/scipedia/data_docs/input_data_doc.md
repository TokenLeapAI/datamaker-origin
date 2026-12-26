# Input data

## `documents.jsonl`

One JSON object per line. Scientific documents to curate.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id |
| `text` | string | yes | Extracted document text |
| `url` | string | no | Source URL; used for exact URL dedup |
| `kind` | string | no | `book` or `paper`; otherwise classified by the LLM |
| `category` | string | no | Educational vs non-educational label; ads / news / blog / spam are dropped |
| `discipline` | string | no | One of the nine paper fields; otherwise classified by the LLM |

Quick fixture: nine rows covering a physics book, two near-duplicate math papers, a contaminated paper, an ad, a garbled scan, French notes, a tiny fragment, and unlabeled classroom notes.

## `benchmarks.jsonl`

Holdout strings used only for decontamination.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | no | Benchmark item id |
| `text` | string | yes | Problem / solution text; 20-grams are collected from this field |

Quick fixture: one functional-analysis lemma that overlaps `paper_contam`.
