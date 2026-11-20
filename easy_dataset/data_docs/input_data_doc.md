# Input data

## `documents` (JSONL)

Stand-in for Easy Dataset’s document-parsing stage (TXT / Markdown / DOCX→Markdown / PDF→text).

Each line is a JSON object:

| Field | Required | Type | Notes |
|-------|----------|------|-------|
| `id` | yes | string | Unique document id |
| `text` | yes | string | Non-empty extracted document text |

Quick-run fixture: `io_data/input_data/documents.jsonl` — one short financial ASU 2023-09 excerpt.

## `eval_questions` (JSONL)

Held-out items for `eval_judge.py` (upstream LLM-as-judge path).

| Field | Required | Type | Notes |
|-------|----------|------|-------|
| `id` | yes | string | Unique eval item id (resume key) |
| `question` | yes | string | Non-empty question text |
| `reference_answer` | yes | string | Ground-truth / teacher answer |
| `question_type` | no | string | `short_answer` or `open_ended` (default `open_ended`) |
| `model_answer` | for `judge_only` | string | Student / fine-tuned model answer to score |

Quick-run fixture: `io_data/input_data/eval_questions.jsonl` — three ASU-themed items with provided answers.
