# Input data

## `legal_qa.jsonl`

One JSON object per line. Yes/No legal items.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable item id |
| `question` | string | yes | Legal question |
| `ground_truth` | string | yes | `Yes` / `No` (also accepts `answer`, `true` / `false`, entailment labels) |
| `task` | string | no | Task name copied into later rows (default `legal_qa`) |
| `contract` | string | no | Short policy or clause text |
| `context` | string | no | Alternate short context if `contract` is empty |
| `document` | string | no | Long document; used when `contract` is empty. Split into snippets and retrieved by question-token overlap |
| `snippets` | string[] | no | Pre-split snippets |

Items missing a question, a Yes/No gold label, or usable context are skipped.

Quick fixture: four items under `io_data/input_data/legal_qa.jsonl` — consumer QA, contracts QA, privacy-policy entailment, and one long POA document.
