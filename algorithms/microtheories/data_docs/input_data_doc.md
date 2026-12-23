# Input data

## `documents.jsonl`

One JSON object per line. Topical QA items used as fact-extraction seeds. The filename is `documents.jsonl`; rows are questions, not free-form documents.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable question id (copied to `qid` on fact rows) |
| `question` | string | yes | Question text (`{question}` in `prompts/facts.md`) |
| `answer` | string | yes | Gold / supporting answer (`{answer}` in `prompts/facts.md`) |

Quick fixture: four photosynthesis QA rows under `io_data/input_data/documents.jsonl` (`q1`–`q4`).
