# Output data

Each run writes under `io_data/output_data/run-<timestamp>/`.

## `per_doc_qa.jsonl`

One record per source document after hierarchical summarization and QA generation.

**Minimum fields**

| Field | Description |
|-------|-------------|
| `id` | Document id |
| `text` | Source text |
| `full_summary` | Global summary |
| `hierarchical_qas` | List of hierarchical QA objects |
| `diverse_qas` | List of diverse QA objects |
| `multi_hop_qas` | List of multi-hop QA objects |

Each QA object includes `question`, `answer`, `qa_type`, `chunk_level`, and usually `prompt_name`.

**Extra fields** (`--include-extra-fields`): `title`, `model`, `generated_at`, `medium_chunk_count`, `small_chunk_count`.

## `conversations.jsonl`

Usually one multi-document conversation assembled with Section 3.2 sampling.

**Minimum fields**

| Field | Description |
|-------|-------------|
| `id` | Conversation id |
| `doc_ids` | Ordered document ids |
| `conversations` | List of `{role, content}` turns (`user` / `assistant`) |

**Extra fields:** `model`, `generated_at`, `full_summaries`.

## `run.log`

Stage-level logging for the run. With `--print-llm-io`, also contains full LLM prompts and responses.
