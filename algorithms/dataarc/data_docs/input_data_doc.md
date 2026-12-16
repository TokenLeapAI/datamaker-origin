# Input data

## `documents.jsonl`

One JSON object per line.

| Field | Required | Description |
|-------|----------|-------------|
| `id` | yes | Unique document id |
| `text` | yes | Non-empty domain text (stand-in for MinerU PDF extract) |

Quick fixture: 2 short grade-school math passages.

## `demo_examples.jsonl`

Optional few-shot examples for keyword / pattern / generation prompts.

| Field | Required | Description |
|-------|----------|-------------|
| `input` | yes | Example question / instruction |
| `output` | yes | Example answer (include `####` final answer for GSM8K-style tasks) |

Quick fixture: 2 GSM8K-style demos.
