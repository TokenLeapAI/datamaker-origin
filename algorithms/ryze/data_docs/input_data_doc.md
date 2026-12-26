# Input data

## `documents.jsonl`

One JSON object per line. Already-extracted biomedical papers.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable paper id |
| `title` | string | no | Paper title; used for near-duplicate dropping |
| `markdown` | string | no | Paper Markdown, copied into `layout.jsonl` |
| `layout` | object[] | no | Layout blocks: headings, paragraphs, captions, figures, tables |

Figure blocks typically include `label` and `ocr_annotation`. Table blocks typically include Markdown table `text`. Caption blocks include `kind` (`figure` or `table`) and `label`.

Quick fixture: three papers under `io_data/input_data/documents.jsonl` — a BRAF organoid blot / table paper, a CRISPR TP53 paper, and a near-duplicate BRAF paper. Captions and referring text on the first paper contain the OCR typo `V6OOE`.

## `forbidden.jsonl`

Holdout questions used only for overlap filtering.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | no | Holdout id |
| `question` | string | yes | Benchmark question text |
| `answer` | string | no | Holdout answer; unused by the runner |

Quick fixture: one LAB-Bench-style cloning question that does not overlap the generated QA.
