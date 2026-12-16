# Output data

Each run writes under `io_data/output_data/run-<timestamp>/`.

## `bridge_questions.jsonl`

| Field | Required | Description |
|-------|----------|-------------|
| `question_type` | yes | Always `bridge` |
| `resume_key` | yes | `source::target::entity` |
| `source_doc_id` | yes | Document A id |
| `target_doc_id` | yes | Document B id |
| `bridge_entity` | yes | Bridge entity name |
| `question` | yes | Final multi-hop question (post-polish) |
| `answer` | yes | Final answer |
| `polish_status` | yes | `PASS` / `ADJUST` / `REWORKED` / `ERROR` |

With `--include-extra-fields`: `source_doc`, `target_doc`, `bridge_entity_detail`, `sub_questions`, `multi_hop_question`, `polish_result`, `model`, `generated_at`.

## `comparison_questions.jsonl`

| Field | Required | Description |
|-------|----------|-------------|
| `question_type` | yes | Always `comparison` |
| `resume_key` | yes | `source::target::entity_a::entity_b::attribute` |
| `source_doc_id` | yes | Entity A document id |
| `target_doc_id` | yes | Entity B document id |
| `entity_a` / `entity_b` | yes | Compared entities |
| `attribute_compared` | yes | Attribute name |
| `question` / `answer` | yes | Final QA |
| `polish_status` | yes | Polish outcome |

With `--include-extra-fields`: `facts`, `relevant_paragraphs`, `document_a`, `document_b`, `query_result`, `polish_result`, `model`, `generated_at`.

## `run.log`

Stage-level logging for the run. With `--print-llm-io`, also contains full LLM prompts and responses.
