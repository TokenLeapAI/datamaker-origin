# Input data

## `seeds.jsonl`

Solved MWPs used as few-shot examples and as the duplicate-question pool.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable seed id |
| `grade` | int | yes | Grade level |
| `standard` | string | no | Standards code such as `3.MG.1` |
| `math_topic` | string | yes | Topic text filled into generation prompts |
| `question` | string | yes | Word-problem text |
| `solution` | string | yes | Readable solution ending with `The final answer is …` |

Quick fixture: three solved seeds (area, multiplication, volume).

## `asdiv.jsonl`

ASDIV-style items to label. Same fields as seeds, except `solution` may be empty. Empty solutions are generated in stage 2.

Quick fixture: one grade-4 addition item with an empty solution and one grade-5 fraction item with a provided solution.

## `targets.jsonl`

Generation targets.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Target id; reused as the synthetic item id |
| `grade` | int | yes | Target grade |
| `standard` | string | no | Target standard |
| `math_topic` | string | yes | Target topic |

Quick fixture: grade-3 addition, grade-4 division with remainders, and grade-5 like-denominator fractions.
