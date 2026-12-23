# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `questions.jsonl` | Questioner outputs |
| `grounding.jsonl` | No-document answers and `ungrounded` flag |
| `responses.jsonl` | Responder-group answers |
| `verifications.jsonl` | Per-response verifier votes and majority |
| `kept.jsonl` | Solvable pairs (at least one majority-correct response) |
| `filtered.jsonl` | Ungrounded questions or all-incorrect groups |
| `run_summary.json` | End-of-run counts and final history |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

## `questions.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `cluster_id` | string | Source cluster id |
| `question` | string | Questioner question |
| `answer` | string | Questioner reference answer |
| `question_docs` | list[string] | Document ids shown to the questioner |

## `grounding.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `cluster_id` | string | Source cluster id |
| `question` | string | Question |
| `ref_answer` | string | Questioner reference answer |
| `no_doc_answer` | string | Answer produced without documents |
| `ungrounded` | bool | True if the no-doc answer matches the reference |

## `responses.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `cluster_id` | string | Source cluster id |
| `g` | int | 0-based responder index |
| `answer` | string | Parsed responder answer |
| `question` | string | Question |

## `verifications.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `cluster_id` | string | Source cluster id |
| `g` | int | Responder index |
| `response` | string | Responder answer being judged |
| `votes` | list[bool] | Per-vote equivalence decisions |
| `majority_correct` | bool | True if at least half of votes are true |

## `kept.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `cluster_id` | string | Source cluster id |
| `question` | string | Question |
| `answer` | string | Reference answer |
| `responses` | list[string] | Responder-group answers |
| `correct_flags` | list[bool] | Per-response majority-correct flags |
| `success_rate` | float | Mean of `correct_flags` |
| `questioner_gaussian_reward` | float | Gaussian proxy peaking near success rate 0.5 |
| `question_docs` | list[string] | Questioner document ids |
| `all_docs` | list[string] | Full cluster document ids |

## `filtered.jsonl`

Ungrounded rows: `cluster_id`, `question`, `answer`, `reason` (`ungrounded`).

All-incorrect rows: the kept-row fields plus `reason: all_incorrect`.

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `clusters` | int | Clusters attempted (after `max_clusters`) |
| `questions` | int | Questions generated |
| `ground_filtered` | int | Questions dropped as ungrounded |
| `kept` | int | Kept pairs |
| `filtered` | int | Filtered pairs (ungrounded + all-incorrect) |
| `fail` | int | Questioner / responder call failures |
| `history_final` | list | Final questioner history (`question`, `answer`) |
