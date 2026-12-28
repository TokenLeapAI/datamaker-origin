# Input data

## `posts.jsonl`

One JSON object per line. Stack Exchange-style question posts.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `post_id` | string | yes | Stable post id |
| `site` | string | no | Site tag such as `cooking`; copied through, not used by the filter |
| `question` | string | yes | Question text |
| `answers` | object[] | yes | Candidate answers |
| `answers[].text` | string | yes | Answer body |
| `answers[].votes` | int | yes | Vote count. The runner treats the highest-vote answer as the top answer |

A post is kept only if that top answer’s votes are ≥ the fixture’s `vote_percentile` threshold and the answer has at least `min_answer_sentences` sentences.

Quick fixture: four cooking posts under `io_data/input_data/posts.jsonl` — steak char and rice/glass posts that can pass, plus a low-vote egg post and a short milk post that the filters can drop.
